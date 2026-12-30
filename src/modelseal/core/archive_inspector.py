from __future__ import annotations

import bz2
import gzip
import lzma
import posixpath
import re
import struct
import tarfile
from dataclasses import dataclass
from pathlib import Path

from modelseal.domain.models import (
    ArchiveInspectionReport,
    ArchiveMemberInfo,
    Finding,
    Severity,
)

_ZIP_EOCD_SIG = b"PK\x05\x06"
_ZIP_CD_SIG = b"PK\x01\x02"
_ZIP_LFH_SIG = b"PK\x03\x04"
_ZIP64_EOCD_LOC_SIG = b"PK\x06\x07"
_ZIP64_EOCD_SIG = b"PK\x06\x06"
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:[\\/]")
_NESTED_ARCHIVE_EXTS = frozenset({".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".pt", ".pth", ".ckpt", ".keras", ".skops", ".npz"})


@dataclass(frozen=True)
class ArchivePolicyLimits:
    """Configurable DoS and structural forensics limits for hardened archive inspection."""

    max_members: int = 10_000
    max_compression_ratio: float = 100.0
    max_member_uncompressed_bytes: int = 20 * 1024 * 1024 * 1024  # 20 GiB per shard member
    max_total_uncompressed_bytes: int = 100 * 1024 * 1024 * 1024  # 100 GiB total archive
    min_ratio_check_bytes: int = 64 * 1024  # Ignore trivial ratios on tiny metadata files (<64 KiB)
    max_nesting_depth: int = 2
    max_stream_peek_bytes: int = 2 * 1024 * 1024  # 2 MiB cap for gzip/bz2/lzma probe


def is_unsafe_member_path(name: str) -> str | None:
    """Check whether an archive member path attempts Zip-Slip / Tar-Slip traversal or absolute write."""
    if "\x00" in name:
        return "null_byte_in_path"
    if name.startswith("/") or name.startswith("\\"):
        return "absolute_path"
    if _WIN_DRIVE_RE.match(name):
        return "windows_drive_path"
    normalized = name.replace("\\", "/")
    parts = [p for p in normalized.split("/") if p]
    if ".." in parts:
        return "parent_directory_traversal"
    canon = posixpath.normpath(normalized)
    if canon.startswith("..") or canon.startswith("/"):
        return "normalized_escape"
    return None


class HardenedArchiveInspector:
    """Zero-trust low-level archive forensics inspector for ZIP, TAR, 7z, and compressed streams.

    Directly parses BOTH ZIP Central Directory (`PK\\x01\\x02`) AND Local File Headers (`PK\\x03\\x04`)
    from raw bytes to catch parser-differential bypasses that evade Python's standard `zipfile` module:
    - CVE-2025-1945: Local-header vs Central-Directory filename mismatch
    - CVE-2025-1944: Manipulated general-purpose encryption/descriptor bit flags
    - Duplicate Central Directory entry shadowing
    - Zip-Slip / Tar-Slip path traversal, symlink/hardlink escapes, and device nodes
    - Zip-bomb / decompression-ratio & compressed-stream bombs
    """

    def __init__(self, limits: ArchivePolicyLimits | None = None) -> None:
        self.limits = limits or ArchivePolicyLimits()

    def inspect_zip(self, path: Path | str) -> ArchiveInspectionReport:
        p = Path(path)
        file_size = p.stat().st_size
        findings: list[Finding] = []
        members: list[ArchiveMemberInfo] = []

        with p.open("rb") as fh:
            eocd_info = self._locate_eocd(fh, file_size)
            if eocd_info is None:
                findings.append(
                    Finding(
                        rule_id="MS-ARC-009",
                        title="Corrupted or Truncated ZIP End-of-Central-Directory",
                        severity=Severity.HIGH,
                        category="archive_forensics",
                        file_path=str(p),
                        message="File begins with ZIP magic but lacks a valid End-of-Central-Directory record.",
                        cve_refs=("CVE-2025-1944",),
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        remediation="Reject malformed ZIP model archives; re-export as SafeTensors.",
                    )
                )
                return ArchiveInspectionReport("zip", 0, file_size, 0, 0.0, (), tuple(findings))

            cd_offset, cd_size, total_entries = eocd_info
            if total_entries > self.limits.max_members:
                findings.append(
                    Finding(
                        rule_id="MS-ARC-006",
                        title="Archive Member Count Exceeds DoS Bound",
                        severity=Severity.HIGH,
                        category="dos_limit",
                        file_path=str(p),
                        message=f"ZIP declares {total_entries} members (limit={self.limits.max_members}).",
                        remediation="Reject archives with excessive member counts to prevent CI runner DoS.",
                        evidence={"declared_members": total_entries, "limit": self.limits.max_members},
                    )
                )
                return ArchiveInspectionReport("zip", total_entries, file_size, 0, 0.0, (), tuple(findings))

            if cd_offset < 0 or cd_offset + cd_size > file_size:
                findings.append(
                    Finding(
                        rule_id="MS-ARC-009",
                        title="ZIP Central Directory Offset Out of Bounds",
                        severity=Severity.HIGH,
                        category="archive_forensics",
                        file_path=str(p),
                        message=f"Central directory range [{cd_offset}, {cd_offset + cd_size}) exceeds file size {file_size}.",
                        cve_refs=("CVE-2025-1944",),
                        remediation="Reject structurally tampered ZIP archives.",
                    )
                )
                return ArchiveInspectionReport("zip", 0, file_size, 0, 0.0, (), tuple(findings))

            fh.seek(cd_offset)
            cd_data = fh.read(cd_size)

            pos = 0
            seen_names: dict[str, int] = {}
            total_comp = 0
            total_uncomp = 0
            max_ratio = 0.0
            parsed_count = 0

            while pos + 46 <= len(cd_data) and parsed_count < self.limits.max_members:
                if cd_data[pos : pos + 4] != _ZIP_CD_SIG:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-009",
                            title="Unexpected Signature Inside ZIP Central Directory",
                            severity=Severity.HIGH,
                            category="archive_forensics",
                            file_path=str(p),
                            message=f"Expected PK\\x01\\x02 at CD offset {pos}, found {cd_data[pos : pos + 4].hex()}.",
                            cve_refs=("CVE-2025-1944",),
                        )
                    )
                    break

                (
                    _ver_made,
                    _ver_need,
                    cd_flags,
                    comp_method,
                    _mod_time,
                    _mod_date,
                    _crc32,
                    comp_size,
                    uncomp_size,
                    fname_len,
                    extra_len,
                    comment_len,
                    _disk_start,
                    _int_attr,
                    ext_attr,
                    lfh_offset,
                ) = struct.unpack("<HHHHHHIIIHHHHHII", cd_data[pos + 4 : pos + 46])

                name_start = pos + 46
                name_end = name_start + fname_len
                extra_end = name_end + extra_len
                next_pos = extra_end + comment_len
                if next_pos > len(cd_data):
                    break

                raw_name = cd_data[name_start:name_end]
                cd_name = raw_name.decode("utf-8", errors="replace")
                extra_bytes = cd_data[name_end:extra_end]

                # Handle ZIP64 extra field (header ID 0x0001) when sizes/offset are 0xFFFFFFFF
                if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or lfh_offset == 0xFFFFFFFF:
                    uncomp_size, comp_size, lfh_offset = self._parse_zip64_extra(
                        extra_bytes, uncomp_size, comp_size, lfh_offset
                    )

                # Inspect matching Local File Header (PK\x03\x04) directly!
                local_name: str | None = None
                lfh_flags: int | None = None
                if 0 <= lfh_offset and lfh_offset + 30 <= file_size:
                    fh.seek(lfh_offset)
                    lfh_head = fh.read(30)
                    if lfh_head[:4] == _ZIP_LFH_SIG:
                        lfh_flags = struct.unpack("<H", lfh_head[6:8])[0]
                        lfh_fname_len = struct.unpack("<H", lfh_head[26:28])[0]
                        local_name = fh.read(lfh_fname_len).decode("utf-8", errors="replace")
                    else:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-003",
                                title="ZIP Local File Header Missing or Tampered",
                                severity=Severity.HIGH,
                                category="archive_forensics",
                                file_path=str(p),
                                member_path=cd_name,
                                message=f"Member '{cd_name}' points to offset {lfh_offset} without PK\\x03\\x04 signature.",
                                cve_refs=("CVE-2025-1944",),
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                            )
                        )

                # 1. CVE-2025-1945: Local vs Central Directory filename mismatch!
                if local_name is not None and local_name != cd_name:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-001",
                            title="ZIP Local-vs-Central-Directory Filename Mismatch (Parser Differential)",
                            severity=Severity.CRITICAL,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=(
                                f"Central Directory names member '{cd_name}' while Local File Header names it "
                                f"'{local_name}'. Attackers exploit this to hide malicious pickles from scanners."
                            ),
                            cve_refs=("CVE-2025-1945",),
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                            remediation="Immediately block archives with header-name discrepancies.",
                            evidence={"central_dir_name": cd_name, "local_header_name": local_name, "lfh_offset": lfh_offset},
                        )
                    )

                # 2. CVE-2025-1944: Manipulated bit flags (fake encryption bit or LFH/CD flag mismatch)
                if lfh_flags is not None and (lfh_flags & 0x0001) != (cd_flags & 0x0001):
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-003",
                            title="ZIP Encryption Flag Bit Mismatch Between Local & Central Headers",
                            severity=Severity.HIGH,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=(
                                f"Member '{cd_name}' has conflicting encryption flags (CD=0x{cd_flags:04x}, "
                                f"LFH=0x{lfh_flags:04x}), a known PickleScan/ZIP scanner bypass technique."
                            ),
                            cve_refs=("CVE-2025-1944",),
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                            evidence={"cd_flags": cd_flags, "lfh_flags": lfh_flags},
                        )
                    )
                elif (cd_flags & 0x0001) != 0:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-003",
                            title="Encrypted ZIP Member Inside Model Archive",
                            severity=Severity.HIGH,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=f"Member '{cd_name}' sets ZIP encryption flag (0x0001), preventing static inspection.",
                            cve_refs=("CVE-2025-1944",),
                            remediation="Reject encrypted model archive entries.",
                            evidence={"cd_flags": cd_flags},
                        )
                    )

                # 3. Duplicate Central Directory entry shadowing
                seen_names[cd_name] = seen_names.get(cd_name, 0) + 1
                if seen_names[cd_name] == 2:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-002",
                            title="Duplicate ZIP Member Name (Archive Shadowing Attack)",
                            severity=Severity.HIGH,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=(
                                f"Member '{cd_name}' appears multiple times in ZIP Central Directory; "
                                "scanners and PyTorch loaders can read different payloads."
                            ),
                            cve_refs=("CVE-2025-1945",),
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                        )
                    )

                # 4. Zip-Slip path traversal check (on BOTH central dir name AND local name!)
                for candidate_name in (cd_name, local_name):
                    if not candidate_name:
                        continue
                    unsafe_reason = is_unsafe_member_path(candidate_name)
                    if unsafe_reason is not None:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-004",
                                title="Zip-Slip Path Traversal Member Detected",
                                severity=Severity.CRITICAL,
                                category="archive_forensics",
                                file_path=str(p),
                                member_path=candidate_name,
                                message=f"Archive member '{candidate_name}' violates path safety ({unsafe_reason}).",
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                                remediation="Block archive; never extract members containing traversal or absolute paths.",
                                evidence={"reason": unsafe_reason},
                            )
                        )
                        break

                # 5. Zip-Bomb / Decompression Ratio & Size limits
                total_comp += comp_size
                total_uncomp += uncomp_size
                ratio = (uncomp_size / comp_size) if comp_size > 0 else (float(uncomp_size) if uncomp_size > 0 else 0.0)
                if uncomp_size >= self.limits.min_ratio_check_bytes:
                    max_ratio = max(max_ratio, ratio)
                    if ratio > self.limits.max_compression_ratio:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-006",
                                title="Suspicious Compression Ratio (Potential Zip-Bomb)",
                                severity=Severity.HIGH,
                                category="dos_limit",
                                file_path=str(p),
                                member_path=cd_name,
                                message=(
                                    f"Member '{cd_name}' has compression ratio {ratio:.1f}x "
                                    f"({comp_size} -> {uncomp_size} bytes, limit={self.limits.max_compression_ratio}x)."
                                ),
                                remediation="Reject high-ratio zip bombs before extraction.",
                                evidence={"compressed": comp_size, "uncompressed": uncomp_size, "ratio": round(ratio, 2)},
                            )
                        )
                if uncomp_size > self.limits.max_member_uncompressed_bytes:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-006",
                            title="Archive Member Exceeds Uncompressed Size Limit",
                            severity=Severity.HIGH,
                            category="dos_limit",
                            file_path=str(p),
                            member_path=cd_name,
                            message=f"Member '{cd_name}' expands to {uncomp_size} bytes (limit={self.limits.max_member_uncompressed_bytes}).",
                        )
                    )

                # 6. Nested archive detection (common obfuscation wrapper)
                member_ext = Path(cd_name).suffix.lower()
                if member_ext in _NESTED_ARCHIVE_EXTS and not cd_name.lower().endswith(".weights.h5"):
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-007",
                            title="Nested Archive Embedded Inside Model ZIP",
                            severity=Severity.MEDIUM,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=f"Nested archive member '{cd_name}' found inside ZIP container.",
                            remediation="Unpack and inspect nested archives explicitly or convert model to SafeTensors.",
                        )
                    )

                is_symlink = ((ext_attr >> 16) & 0o170000) == 0o120000
                if is_symlink:
                    findings.append(
                        Finding(
                            rule_id="MS-ARC-005",
                            title="Symlink Entry Inside ZIP Archive",
                            severity=Severity.HIGH,
                            category="archive_forensics",
                            file_path=str(p),
                            member_path=cd_name,
                            message=f"ZIP member '{cd_name}' carries UNIX symlink mode bits, posing a symlink-escape risk.",
                        )
                    )

                members.append(
                    ArchiveMemberInfo(
                        name=cd_name,
                        compressed_size=comp_size,
                        uncompressed_size=uncomp_size,
                        compression_method=comp_method,
                        is_dir=cd_name.endswith("/"),
                        is_symlink=is_symlink,
                        flag_bits=cd_flags,
                        local_header_name=local_name,
                    )
                )
                pos = next_pos
                parsed_count += 1

            if total_uncomp > self.limits.max_total_uncompressed_bytes:
                findings.append(
                    Finding(
                        rule_id="MS-ARC-006",
                        title="Total Archive Uncompressed Size Exceeds Limit",
                        severity=Severity.HIGH,
                        category="dos_limit",
                        file_path=str(p),
                        message=f"Total expanded size {total_uncomp} bytes exceeds limit {self.limits.max_total_uncompressed_bytes}.",
                    )
                )

        return ArchiveInspectionReport(
            archive_type="zip",
            member_count=len(members),
            total_compressed_bytes=total_comp,
            total_uncompressed_bytes=total_uncomp,
            max_ratio_observed=max_ratio,
            members=tuple(members),
            findings=tuple(findings),
        )

    def inspect_tar(self, path: Path | str) -> ArchiveInspectionReport:
        p = Path(path)
        file_size = p.stat().st_size
        findings: list[Finding] = []
        members: list[ArchiveMemberInfo] = []
        total_uncomp = 0

        try:
            with tarfile.open(p, mode="r:*") as tf:
                for idx, ti in enumerate(tf):
                    if idx >= self.limits.max_members:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-006",
                                title="TAR Member Count Exceeds DoS Bound",
                                severity=Severity.HIGH,
                                category="dos_limit",
                                file_path=str(p),
                                message=f"TAR archive exceeded {self.limits.max_members} member limit.",
                            )
                        )
                        break

                    unsafe_reason = is_unsafe_member_path(ti.name)
                    if unsafe_reason is not None:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-004",
                                title="Tar-Slip Path Traversal Member Detected",
                                severity=Severity.CRITICAL,
                                category="archive_forensics",
                                file_path=str(p),
                                member_path=ti.name,
                                message=f"TAR entry '{ti.name}' violates path safety ({unsafe_reason}).",
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                            )
                        )

                    if ti.issym() or ti.islnk():
                        link_unsafe = is_unsafe_member_path(ti.linkname)
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-005",
                                title="Symlink or Hardlink Inside TAR Model Archive",
                                severity=Severity.CRITICAL if link_unsafe else Severity.HIGH,
                                category="archive_forensics",
                                file_path=str(p),
                                member_path=ti.name,
                                message=f"TAR entry '{ti.name}' links to '{ti.linkname}'.",
                                evidence={"linkname": ti.linkname, "is_symlink": ti.issym(), "is_hardlink": ti.islnk()},
                            )
                        )

                    if ti.ischr() or ti.isblk() or ti.isfifo():
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-005",
                                title="Special Device/FIFO Node Inside TAR Archive",
                                severity=Severity.CRITICAL,
                                category="archive_forensics",
                                file_path=str(p),
                                member_path=ti.name,
                                message=f"TAR entry '{ti.name}' is a special device/FIFO node.",
                            )
                        )

                    total_uncomp += max(0, ti.size)
                    members.append(
                        ArchiveMemberInfo(
                            name=ti.name,
                            compressed_size=file_size,
                            uncompressed_size=max(0, ti.size),
                            compression_method=0,
                            is_dir=ti.isdir(),
                            is_symlink=ti.issym() or ti.islnk(),
                            link_target=ti.linkname if (ti.issym() or ti.islnk()) else None,
                        )
                    )
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="MS-ARC-009",
                    title="Malformed TAR Archive",
                    severity=Severity.HIGH,
                    category="archive_forensics",
                    file_path=str(p),
                    message=f"Failed to parse TAR archive safely: {type(exc).__name__}: {exc}",
                )
            )

        ratio = (total_uncomp / file_size) if file_size > 0 else 0.0
        if total_uncomp >= self.limits.min_ratio_check_bytes and ratio > self.limits.max_compression_ratio:
            findings.append(
                Finding(
                    rule_id="MS-ARC-006",
                    title="Suspicious TAR Compression Ratio (Potential Bomb)",
                    severity=Severity.HIGH,
                    category="dos_limit",
                    file_path=str(p),
                    message=f"TAR expands {ratio:.1f}x ({file_size} -> {total_uncomp} bytes).",
                )
            )

        return ArchiveInspectionReport(
            archive_type="tar",
            member_count=len(members),
            total_compressed_bytes=file_size,
            total_uncompressed_bytes=total_uncomp,
            max_ratio_observed=ratio,
            members=tuple(members),
            findings=tuple(findings),
        )

    def inspect_compressed_stream(self, path: Path | str, compression: str) -> ArchiveInspectionReport:
        """Bounded streaming probe for gzip/bz2/lzma single-stream files (e.g., compressed `.joblib` / `.pkl.gz`)."""
        p = Path(path)
        comp_size = p.stat().st_size
        findings: list[Finding] = []
        cap = self.limits.max_stream_peek_bytes
        decompressed_len = 0
        truncated = False

        try:
            opener = {"gzip": gzip.open, "bz2": bz2.open, "xz": lzma.open}.get(compression)
            if opener is not None:
                with opener(p, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        decompressed_len += len(chunk)
                        if decompressed_len > cap:
                            truncated = True
                            break
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="MS-ARC-009",
                    title="Corrupted Compressed Stream",
                    severity=Severity.MEDIUM,
                    category="archive_forensics",
                    file_path=str(p),
                    message=f"Error reading {compression} stream: {type(exc).__name__}: {exc}",
                )
            )

        ratio = (decompressed_len / comp_size) if comp_size > 0 else 0.0
        if decompressed_len >= self.limits.min_ratio_check_bytes and ratio > self.limits.max_compression_ratio:
            findings.append(
                Finding(
                    rule_id="MS-ARC-006",
                    title="Compressed Stream Exceeds Safe Expansion Ratio (Decompression Bomb)",
                    severity=Severity.HIGH,
                    category="dos_limit",
                    file_path=str(p),
                    message=(
                        f"{compression} stream expanded >= {decompressed_len} bytes from {comp_size} bytes "
                        f"({ratio:.1f}x > {self.limits.max_compression_ratio}x limit"
                        + (", probe truncated at cap" if truncated else "")
                        + ")."
                    ),
                    evidence={"compression": compression, "compressed_bytes": comp_size, "probed_bytes": decompressed_len},
                )
            )

        return ArchiveInspectionReport(
            archive_type="compressed_stream",
            member_count=1,
            total_compressed_bytes=comp_size,
            total_uncompressed_bytes=decompressed_len,
            max_ratio_observed=ratio,
            members=(
                ArchiveMemberInfo(
                    name=p.stem,
                    compressed_size=comp_size,
                    uncompressed_size=decompressed_len,
                    compression_method=0,
                ),
            ),
            findings=tuple(findings),
        )

    @staticmethod
    def _locate_eocd(fh, file_size: int) -> tuple[int, int, int] | None:
        if file_size < 22:
            return None
        read_len = min(file_size, 65536 + 22)
        fh.seek(file_size - read_len)
        tail = fh.read(read_len)
        eocd_pos = tail.rfind(_ZIP_EOCD_SIG)
        if eocd_pos < 0 or eocd_pos + 22 > len(tail):
            return None
        _, _, _, total_entries, cd_size, cd_offset, _ = struct.unpack("<HHHHIIH", tail[eocd_pos + 4 : eocd_pos + 22])

        # Check ZIP64 End-of-Central-Directory Locator immediately preceding EOCD
        if (total_entries == 0xFFFF or cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF) and eocd_pos >= 20:
            loc = tail[eocd_pos - 20 : eocd_pos]
            if loc[:4] == _ZIP64_EOCD_LOC_SIG:
                z64_offset = struct.unpack("<Q", loc[8:16])[0]
                if z64_offset + 56 <= file_size:
                    fh.seek(z64_offset)
                    z64 = fh.read(56)
                    if z64[:4] == _ZIP64_EOCD_SIG:
                        _, _, _, _, _, total_entries, cd_size, cd_offset = struct.unpack("<QHHIIQQQ", z64[4:56])
        return cd_offset, cd_size, total_entries

    @staticmethod
    def _parse_zip64_extra(extra: bytes, uncomp: int, comp: int, lfh_off: int) -> tuple[int, int, int]:
        pos = 0
        while pos + 4 <= len(extra):
            hdr_id, sz = struct.unpack("<HH", extra[pos : pos + 4])
            pos += 4
            data = extra[pos : pos + sz]
            pos += sz
            if hdr_id == 0x0001:
                cur = 0
                if uncomp == 0xFFFFFFFF and cur + 8 <= len(data):
                    uncomp = struct.unpack("<Q", data[cur : cur + 8])[0]
                    cur += 8
                if comp == 0xFFFFFFFF and cur + 8 <= len(data):
                    comp = struct.unpack("<Q", data[cur : cur + 8])[0]
                    cur += 8
                if lfh_off == 0xFFFFFFFF and cur + 8 <= len(data):
                    lfh_off = struct.unpack("<Q", data[cur : cur + 8])[0]
                break
        return uncomp, comp, lfh_off
