from __future__ import annotations

import gzip
import io
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path

from modelseal import ArchivePolicyLimits, HardenedArchiveInspector, Severity, is_unsafe_member_path


def _craft_raw_zip(entries: list[dict]) -> bytes:
    """Build a raw ZIP byte stream allowing adversarial local/central header mismatches & flag tampering."""
    body = bytearray()
    cd = bytearray()
    for ent in entries:
        local_name = ent["local_name"].encode("utf-8")
        cd_name = ent.get("cd_name", ent["local_name"]).encode("utf-8")
        data = ent.get("data", b"hello")
        lfh_flags = ent.get("lfh_flags", 0)
        cd_flags = ent.get("cd_flags", lfh_flags)
        ext_attr = ent.get("ext_attr", 0)
        crc = zlib.crc32(data) & 0xFFFFFFFF

        lfh_offset = len(body)
        # Local File Header
        body += struct.pack(
            "<4sHHHHHIIIHH",
            b"PK\x03\x04", 20, lfh_flags, 0, 0, 0, crc, len(data), len(data), len(local_name), 0
        )
        body += local_name
        body += data

        # Central Directory Entry
        cd += struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02", 20, 20, cd_flags, 0, 0, 0, crc, len(data), len(data),
            len(cd_name), 0, 0, 0, 0, ext_attr, lfh_offset
        )
        cd += cd_name

    cd_offset = len(body)
    eocd = struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06", 0, 0, len(entries), len(entries), len(cd), cd_offset, 0
    )
    return bytes(body + cd + eocd)


def test_unsafe_member_path_catches_all_traversal_variants() -> None:
    assert is_unsafe_member_path("archive/data.pkl") is None
    assert is_unsafe_member_path("../../etc/passwd") == "parent_directory_traversal"
    assert is_unsafe_member_path("foo\\..\\..\\evil.py") == "parent_directory_traversal"
    assert is_unsafe_member_path("/etc/cron.d/pwn") == "absolute_path"
    assert is_unsafe_member_path("C:\\Windows\\System32\\pwn.dll") == "windows_drive_path"
    assert is_unsafe_member_path("data.pkl\x00.txt") == "null_byte_in_path"


def test_catches_cve_2025_1945_local_vs_central_filename_mismatch_and_cve_2025_1944_flags(tmp_path: Path) -> None:
    inspector = HardenedArchiveInspector()

    # CVE-2025-1945: Central directory says "readme.txt", Local header says "archive/data.pkl"!
    # CVE-2025-1944: Central directory sets encryption bit 0x1 while Local header is 0x0!
    mal_zip = tmp_path / "bypass.pt"
    mal_zip.write_bytes(
        _craft_raw_zip([
            {
                "local_name": "archive/data.pkl",
                "cd_name": "archive/readme.txt",
                "lfh_flags": 0x0000,
                "cd_flags": 0x0001,
                "data": b"cos\nsystem\n(S'id'\ntR.",
            }
        ])
    )
    rep = inspector.inspect_zip(mal_zip)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "MS-ARC-001" in rule_ids  # Local vs CD filename mismatch
    assert "MS-ARC-003" in rule_ids  # Encryption flag mismatch
    assert any(f.severity == Severity.CRITICAL and "CVE-2025-1945" in f.cve_refs for f in rep.findings)


def test_catches_duplicate_member_shadowing_zip_slip_symlinks_and_nested_archives(tmp_path: Path) -> None:
    inspector = HardenedArchiveInspector()

    bad_zip = tmp_path / "shadow_slip.zip"
    bad_zip.write_bytes(
        _craft_raw_zip([
            {"local_name": "archive/data.pkl", "data": b"benign"},
            {"local_name": "archive/data.pkl", "data": b"malicious"},  # duplicate shadowing
            {"local_name": "../../etc/evil.sh", "data": b"#!/bin/sh"},  # zip-slip
            {"local_name": "inner.zip", "data": b"PK\x05\x06"},  # nested archive
            {"local_name": "link_out", "data": b"/etc/passwd", "ext_attr": (0o120777 << 16)},  # unix symlink
        ])
    )
    rep = inspector.inspect_zip(bad_zip)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "MS-ARC-002" in rule_ids  # duplicate member
    assert "MS-ARC-004" in rule_ids  # zip-slip
    assert "MS-ARC-007" in rule_ids  # nested archive
    assert "MS-ARC-005" in rule_ids  # symlink entry


def test_catches_zip_bomb_and_gzip_stream_bomb(tmp_path: Path) -> None:
    inspector = HardenedArchiveInspector(
        ArchivePolicyLimits(max_compression_ratio=20.0, min_ratio_check_bytes=1024, max_stream_peek_bytes=256 * 1024)
    )

    # Zip bomb: 200 KB of zeroes compresses to ~250 bytes (~800x ratio)
    z_bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(z_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\x00" * (200 * 1024))
    rep_z = inspector.inspect_zip(z_bomb)
    assert any(f.rule_id == "MS-ARC-006" for f in rep_z.findings)
    assert rep_z.max_ratio_observed > 100.0

    # Gzip stream bomb (e.g., malicious .joblib): 512 KB of zeroes compresses to < 1 KB
    gz_bomb = tmp_path / "bomb.joblib"
    gz_bomb.write_bytes(gzip.compress(b"\x00" * (512 * 1024)))
    rep_g = inspector.inspect_compressed_stream(gz_bomb, "gzip")
    assert any(f.rule_id == "MS-ARC-006" for f in rep_g.findings)
    assert rep_g.total_uncompressed_bytes <= (256 * 1024 + 65536)  # Capped! Never OOMs!


def test_tar_inspector_catches_tarslip_symlinks_and_device_nodes(tmp_path: Path) -> None:
    inspector = HardenedArchiveInspector()
    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tf:
        t1 = tarfile.TarInfo("../escape.py")
        t1.size = 4
        tf.addfile(t1, io.BytesIO(b"pass"))

        t2 = tarfile.TarInfo("weights_link")
        t2.type = tarfile.SYMTYPE
        t2.linkname = "/etc/shadow"
        tf.addfile(t2)

        t3 = tarfile.TarInfo("dev_node")
        t3.type = tarfile.CHRTYPE
        tf.addfile(t3)

    rep = inspector.inspect_tar(bad_tar)
    rule_ids = {f.rule_id for f in rep.findings}
    assert "MS-ARC-004" in rule_ids  # Tar-Slip
    assert "MS-ARC-005" in rule_ids  # Symlink + device node
