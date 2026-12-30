from __future__ import annotations

import ast
import bz2
import gzip
import json
import lzma
import re
import struct
import zipfile
from pathlib import Path
from typing import Any

from modelseal.domain.models import Finding, ModelFormat, Severity, SniffResult

# Maximum SafeTensors JSON header allowed by spec & DoS safety (100 MB)
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
_SAFETENSORS_DTYPES = frozenset({
    "BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16", "F16", "BF16",
    "I32", "U32", "F32", "F64", "I64", "U64",
})

_GGUF_MAGIC = b"GGUF"
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_NPY_MAGIC = b"\x93NUMPY"
_ZIP_LOCAL_MAGIC = b"PK\x03\x04"
_ZIP_EMPTY_MAGIC = b"PK\x05\x06"
_ZIP_EOCD_MAGIC = b"PK\x05\x06"
_GZIP_MAGIC = b"\x1f\x8b"
_BZ2_MAGIC = b"BZh"
_XZ_MAGIC = b"\xfd7zXZ\x00"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_SEVENZ_MAGIC = b"7z\xbc\xaf\x27\x1c"

_JINJA_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)

# Expected safe-family extensions mapped to allowed content-sniffed formats.
# Anything outside the allowed set triggers an extension-spoofing finding (CVE-2025-1889).
_EXTENSION_EXPECTED_FORMATS: dict[str, frozenset[ModelFormat]] = {
    ".safetensors": frozenset({ModelFormat.SAFETENSORS}),
    ".gguf": frozenset({ModelFormat.GGUF}),
    ".onnx": frozenset({ModelFormat.ONNX}),
    ".tflite": frozenset({ModelFormat.TFLITE}),
    ".pb": frozenset({ModelFormat.TENSORFLOW_SAVEDMODEL}),
    ".h5": frozenset({ModelFormat.HDF5_KERAS}),
    ".hdf5": frozenset({ModelFormat.HDF5_KERAS}),
    ".keras": frozenset({ModelFormat.KERAS_ZIP, ModelFormat.HDF5_KERAS}),
    ".skops": frozenset({ModelFormat.SKOPS_ZIP}),
    ".npy": frozenset({ModelFormat.NUMPY_NPY}),
    ".npz": frozenset({ModelFormat.NUMPY_NPZ}),
    ".pt": frozenset({ModelFormat.PYTORCH_ZIP, ModelFormat.PICKLE_RAW, ModelFormat.ARCHIVE_TAR}),
    ".pth": frozenset({ModelFormat.PYTORCH_ZIP, ModelFormat.PICKLE_RAW, ModelFormat.ARCHIVE_TAR}),
    ".ckpt": frozenset({ModelFormat.PYTORCH_ZIP, ModelFormat.PICKLE_RAW, ModelFormat.SAFETENSORS}),
    ".bin": frozenset({
        ModelFormat.PYTORCH_ZIP, ModelFormat.PICKLE_RAW, ModelFormat.SAFETENSORS,
        ModelFormat.ONNX, ModelFormat.TENSORFLOW_SAVEDMODEL, ModelFormat.UNKNOWN_BINARY,
    }),
    ".pkl": frozenset({ModelFormat.PICKLE_RAW, ModelFormat.JOBLIB_COMPRESSED, ModelFormat.COMPRESSED_STREAM}),
    ".pickle": frozenset({ModelFormat.PICKLE_RAW, ModelFormat.JOBLIB_COMPRESSED, ModelFormat.COMPRESSED_STREAM}),
    ".joblib": frozenset({ModelFormat.PICKLE_RAW, ModelFormat.JOBLIB_COMPRESSED, ModelFormat.COMPRESSED_STREAM}),
    ".json": frozenset({
        ModelFormat.SAFETENSORS_SHARD_INDEX, ModelFormat.PYTORCH_SHARD_INDEX,
        ModelFormat.HF_CONFIG_JSON, ModelFormat.HF_TOKENIZER_CONFIG,
        ModelFormat.HF_TOKENIZER_JSON, ModelFormat.LORA_ADAPTER_CONFIG, ModelFormat.JSON_GENERIC,
    }),
    ".jinja": frozenset({ModelFormat.JINJA_TEMPLATE, ModelFormat.TEXT_DOC}),
    ".jsonl": frozenset({ModelFormat.DATASET_JSONL, ModelFormat.TEXT_DOC}),
    ".py": frozenset({ModelFormat.PYTHON_SOURCE, ModelFormat.TEXT_DOC}),
}

# Formats that can execute arbitrary code or contain untrusted serialization when disguised as safe formats
_HIGH_RISK_SPOOF_TARGETS = frozenset({
    ModelFormat.PICKLE_RAW,
    ModelFormat.PYTORCH_ZIP,
    ModelFormat.JOBLIB_COMPRESSED,
    ModelFormat.HDF5_KERAS,
    ModelFormat.KERAS_ZIP,
    ModelFormat.ARCHIVE_ZIP,
    ModelFormat.ARCHIVE_7Z,
    ModelFormat.ARCHIVE_TAR,
    ModelFormat.PYTHON_SOURCE,
})


def _read_varint(buf: bytes, pos: int) -> tuple[int, int] | None:
    shift = 0
    val = 0
    while pos < len(buf) and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return None


def _sniff_protobuf_wire(head: bytes, declared_ext: str) -> ModelFormat | None:
    """Zero-dependency pure-Python Protobuf wire sniffer distinguishing ONNX ModelProto & TF SavedModel."""
    if len(head) < 6:
        return None
    pos = 0
    fields_seen: dict[int, list[tuple[int, Any]]] = {}
    steps = 0
    while pos < len(head) and steps < 24:
        tag_res = _read_varint(head, pos)
        if tag_res is None:
            break
        tag, pos = tag_res
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0 or field_num > 100 or wire_type not in (0, 1, 2, 5):
            return None
        if wire_type == 0:
            v_res = _read_varint(head, pos)
            if v_res is None:
                break
            val, pos = v_res
            fields_seen.setdefault(field_num, []).append((0, val))
        elif wire_type == 1:
            if pos + 8 > len(head):
                break
            pos += 8
            fields_seen.setdefault(field_num, []).append((1, None))
        elif wire_type == 5:
            if pos + 4 > len(head):
                break
            pos += 4
            fields_seen.setdefault(field_num, []).append((5, None))
        elif wire_type == 2:
            l_res = _read_varint(head, pos)
            if l_res is None:
                break
            length, pos = l_res
            if length > 2_000_000_000:
                return None
            snippet = head[pos : min(len(head), pos + min(length, 128))]
            fields_seen.setdefault(field_num, []).append((2, snippet))
            if pos + length > len(head):
                break
            pos += length
        steps += 1

    if not fields_seen:
        return None

    # ONNX ModelProto: field 1 = ir_version (varint 1..20), optional 2=producer_name(str), 3=producer_version, 7=graph, 8=opset_import
    f1 = fields_seen.get(1, [])
    if f1 and f1[0][0] == 0 and 1 <= int(f1[0][1]) <= 20:
        onnx_hints = sum(1 for k in (2, 3, 4, 5, 7, 8) if k in fields_seen)
        # TF SavedModel: field 1 = saved_model_schema_version (always 1), field 2 = repeated MetaGraphDef (wire_type 2)
        if int(f1[0][1]) == 1 and 2 in fields_seen and fields_seen[2][0][0] == 2:
            f2_bytes = fields_seen[2][0][1]
            # Check if field 2 looks like printable ASCII producer_name (ONNX) vs nested protobuf MetaGraphDef (TF)
            is_ascii_producer = bool(f2_bytes) and all(32 <= b < 127 for b in f2_bytes)
            if not is_ascii_producer and (declared_ext == ".pb" or 7 not in fields_seen):
                return ModelFormat.TENSORFLOW_SAVEDMODEL
        if onnx_hints >= 1 and (7 in fields_seen or 8 in fields_seen or 2 in fields_seen):
            return ModelFormat.ONNX

    if declared_ext == ".pb" and 1 in fields_seen and 2 in fields_seen:
        return ModelFormat.TENSORFLOW_SAVEDMODEL
    return None


def _looks_like_safetensors(path: Path, head: bytes, file_size: int) -> bool:
    if len(head) < 10 or file_size < 10:
        return False
    header_len = struct.unpack("<Q", head[:8])[0]
    if header_len < 2 or header_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
        return False
    if head[8:9] != b"{":
        return False
    try:
        if 8 + header_len <= len(head):
            raw_hdr = head[8 : 8 + header_len]
        else:
            with path.open("rb") as fh:
                fh.seek(8)
                raw_hdr = fh.read(min(header_len, 2_000_000))
                if len(raw_hdr) < header_len:
                    return False
        parsed = json.loads(raw_hdr.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    if not parsed:
        return True
    for k, v in parsed.items():
        if k == "__metadata__":
            if isinstance(v, dict):
                return True
        elif isinstance(v, dict) and "dtype" in v and "shape" in v and "data_offsets" in v:
            if str(v["dtype"]) in _SAFETENSORS_DTYPES:
                return True
    return False


def _looks_like_pickle_bytes(buf: bytes) -> bool:
    if len(buf) < 2:
        return False
    # Protocol 2..5 starts with PROTO (0x80) followed by protocol version 2..5
    if buf[0] == 0x80 and buf[1] in (2, 3, 4, 5):
        # Verify at least one plausible follow-up opcode (not random binary noise)
        if len(buf) >= 3 and buf[2] in (
            0x95, 0x7D, 0x5D, 0x28, 0x63, 0x8C, 0x58, 0x4E, 0x88, 0x89, 0x4B, 0x4D, 0x4A, 0x71, 0x72, 0x81, 0x8A, 0x94
        ):
            return True
    # Protocol 0 ASCII pickle starting with GLOBAL ('c' + module\nname\n)
    if buf[0:1] == b"c" and b"\n" in buf[:120]:
        lines = buf[:200].split(b"\n")
        if len(lines) >= 3:
            mod = lines[0][1:]
            attr = lines[1]
            if mod and attr and all(32 < b < 127 and b != 32 for b in mod) and all(32 < b < 127 and b != 32 for b in attr):
                return True
    return False


def _classify_zip_subtype(path: Path) -> ModelFormat:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
    except Exception:
        return ModelFormat.ARCHIVE_ZIP

    lower_names = [n.lower() for n in names]
    basenames = {n.rsplit("/", 1)[-1].lower() for n in names}

    if any(n.endswith("data.pkl") for n in lower_names) or ("version" in basenames and "byteorder" in basenames):
        return ModelFormat.PYTORCH_ZIP
    if "config.json" in basenames and (
        "metadata.json" in basenames or any(n.endswith(".weights.h5") for n in lower_names)
    ):
        return ModelFormat.KERAS_ZIP
    if "schema.json" in basenames and any(n.endswith(".npy") or "skops" in n for n in lower_names):
        return ModelFormat.SKOPS_ZIP
    if lower_names and all(n.endswith(".npy") or n.endswith("/") for n in lower_names):
        return ModelFormat.NUMPY_NPZ
    return ModelFormat.ARCHIVE_ZIP


def _safe_decompress_prefix(path: Path, compression: str, max_bytes: int = 65536) -> bytes:
    """Safely read at most `max_bytes` from a compressed stream (immune to decompression bombs)."""
    try:
        if compression == "gzip":
            with gzip.open(path, "rb") as fh:
                return fh.read(max_bytes)
        if compression == "bz2":
            with bz2.open(path, "rb") as fh:
                return fh.read(max_bytes)
        if compression == "xz":
            with lzma.open(path, "rb") as fh:
                return fh.read(max_bytes)
    except Exception:
        return b""
    return b""


def _classify_json_text(text: str, filename_lower: str) -> ModelFormat | None:
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        obj = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    if "weight_map" in obj and isinstance(obj["weight_map"], dict):
        vals = [str(v).lower() for v in obj["weight_map"].values()]
        if any(v.endswith(".safetensors") for v in vals) or "safetensors" in filename_lower:
            return ModelFormat.SAFETENSORS_SHARD_INDEX
        return ModelFormat.PYTORCH_SHARD_INDEX
    if "peft_type" in obj and ("r" in obj or "lora_alpha" in obj or "target_modules" in obj):
        return ModelFormat.LORA_ADAPTER_CONFIG
    if "chat_template" in obj or "tokenizer_class" in obj or filename_lower == "tokenizer_config.json":
        return ModelFormat.HF_TOKENIZER_CONFIG
    if ("model" in obj and "added_tokens" in obj) or filename_lower == "tokenizer.json":
        return ModelFormat.HF_TOKENIZER_JSON
    if any(k in obj for k in ("architectures", "model_type", "auto_map", "num_hidden_layers")):
        return ModelFormat.HF_CONFIG_JSON
    return ModelFormat.JSON_GENERIC


def _looks_like_tar(head: bytes) -> bool:
    return len(head) >= 265 and head[257:262] == b"ustar"


def _looks_like_dataset_jsonl(text: str) -> bool:
    for line in text.splitlines()[:10]:
        s = line.strip()
        if not s:
            continue
        if not s.startswith("{"):
            return False
        try:
            obj = json.loads(s)
        except Exception:
            return False
        return isinstance(obj, dict)
    return False


class MagicByteSniffer:
    """Zero-execution content-aware sniffer detecting 16+ AI/ML formats, extension spoofing, and polyglots.

    Reads only bounded header/tail windows (<= 64 KiB each), maintaining O(1) RAM and sub-millisecond
    latency even on 405B sharded checkpoints or 100 GB GGUF artifacts.
    """

    def __init__(self, *, header_read_bytes: int = 65536, tail_read_bytes: int = 65536) -> None:
        self.header_read_bytes = header_read_bytes
        self.tail_read_bytes = tail_read_bytes

    def sniff(self, path: Path | str) -> tuple[SniffResult, list[Finding]]:
        p = Path(path)
        file_size = p.stat().st_size
        ext = p.suffix.lower()
        fname_lower = p.name.lower()

        with p.open("rb") as fh:
            head = fh.read(self.header_read_bytes)
            tail = b""
            if file_size > self.header_read_bytes:
                seek_pos = max(0, file_size - self.tail_read_bytes)
                fh.seek(seek_pos)
                tail = fh.read(self.tail_read_bytes)
            else:
                tail = head

        magic_hex = head[:16].hex()
        compression: str | None = None
        inner_format: ModelFormat | None = None
        notes: list[str] = []
        detected = ModelFormat.UNKNOWN_BINARY

        # 1. Exact magic-byte signatures (highest priority — content overrides extension)
        if head.startswith(_GGUF_MAGIC) and len(head) >= 8:
            ver = struct.unpack("<I", head[4:8])[0]
            if 1 <= ver <= 3:
                detected = ModelFormat.GGUF
                notes.append(f"gguf_v{ver}")
        elif head.startswith(_HDF5_MAGIC):
            detected = ModelFormat.HDF5_KERAS
        elif head.startswith(_NPY_MAGIC):
            detected = ModelFormat.NUMPY_NPY
        elif len(head) >= 8 and head[4:8] == b"TFL3":
            detected = ModelFormat.TFLITE
        elif head.startswith(_SEVENZ_MAGIC):
            detected = ModelFormat.ARCHIVE_7Z
        elif head.startswith(_ZIP_LOCAL_MAGIC) or head.startswith(_ZIP_EMPTY_MAGIC):
            detected = _classify_zip_subtype(p)
        elif _looks_like_tar(head):
            detected = ModelFormat.ARCHIVE_TAR
        elif head.startswith(_GZIP_MAGIC) or head.startswith(_BZ2_MAGIC) or head.startswith(_XZ_MAGIC) or head.startswith(_ZSTD_MAGIC):
            if head.startswith(_GZIP_MAGIC):
                compression = "gzip"
            elif head.startswith(_BZ2_MAGIC):
                compression = "bz2"
            elif head.startswith(_XZ_MAGIC):
                compression = "xz"
            else:
                compression = "zstd"
            prefix = _safe_decompress_prefix(p, compression, max_bytes=65536) if compression != "zstd" else b""
            if _looks_like_tar(prefix):
                detected = ModelFormat.ARCHIVE_TAR
                inner_format = ModelFormat.ARCHIVE_TAR
            elif _looks_like_pickle_bytes(prefix):
                detected = ModelFormat.JOBLIB_COMPRESSED if ext == ".joblib" else ModelFormat.COMPRESSED_STREAM
                inner_format = ModelFormat.PICKLE_RAW
            elif prefix.startswith(_NPY_MAGIC):
                detected = ModelFormat.COMPRESSED_STREAM
                inner_format = ModelFormat.NUMPY_NPY
            else:
                detected = ModelFormat.JOBLIB_COMPRESSED if ext == ".joblib" else ModelFormat.COMPRESSED_STREAM
        elif _looks_like_safetensors(p, head, file_size):
            detected = ModelFormat.SAFETENSORS
        elif _looks_like_pickle_bytes(head):
            detected = ModelFormat.PICKLE_RAW
        else:
            # 2. Try Protobuf wire sniffing (ONNX / TF SavedModel) before text classification
            pb_fmt = _sniff_protobuf_wire(head, ext)
            if pb_fmt is not None:
                detected = pb_fmt
            else:
                # 3. Text / JSON / Jinja / Python source classification
                decoded: str | None = None
                if b"\x00" not in head[:4096]:
                    try:
                        # For JSON/Python/Jinja files up to 5 MB, decode safely
                        if file_size <= 5_000_000:
                            decoded = p.read_text(encoding="utf-8")
                        else:
                            decoded = head.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        decoded = None

                if decoded is not None:
                    if ext == ".jsonl" and _looks_like_dataset_jsonl(decoded):
                        detected = ModelFormat.DATASET_JSONL
                    else:
                        json_fmt = _classify_json_text(decoded, fname_lower)
                        if json_fmt is not None:
                            detected = json_fmt
                        elif ext == ".jinja" or (_JINJA_TAG_RE.search(decoded) and ("messages" in decoded or "bos_token" in decoded or "chat" in fname_lower)):
                            detected = ModelFormat.JINJA_TEMPLATE
                        elif ext == ".py" or decoded.startswith("#!/usr/bin/env python") or decoded.startswith("#!/usr/bin/python"):
                            detected = ModelFormat.PYTHON_SOURCE
                        else:
                            # Check if an extensionless or disguised file is actually valid Python with suspicious statements
                            if ext in {"", ".txt"} and any(kw in decoded for kw in ("import ", "def ", "class ")):
                                try:
                                    ast.parse(decoded)
                                    if ext == "":
                                        detected = ModelFormat.PYTHON_SOURCE
                                    else:
                                        detected = ModelFormat.TEXT_DOC
                                except SyntaxError:
                                    detected = ModelFormat.TEXT_DOC
                            else:
                                detected = ModelFormat.TEXT_DOC

        # 4. Polyglot Detection (e.g., ZIP EOCD appended after SafeTensors / PNG / JSON / text)
        polyglot_indicators: list[str] = []
        zip_formats = {
            ModelFormat.PYTORCH_ZIP,
            ModelFormat.KERAS_ZIP,
            ModelFormat.SKOPS_ZIP,
            ModelFormat.NUMPY_NPZ,
            ModelFormat.ARCHIVE_ZIP,
        }
        if detected not in zip_formats and file_size >= 22:
            eocd_idx = tail.rfind(_ZIP_EOCD_MAGIC)
            if eocd_idx >= 0 and (len(tail) - eocd_idx) >= 22:
                # Validate EOCD comment_len matches remaining tail length to prevent false positives on random tensor bytes
                comment_len = struct.unpack("<H", tail[eocd_idx + 20 : eocd_idx + 22])[0]
                if eocd_idx + 22 + comment_len == len(tail):
                    polyglot_indicators.append("trailing_zip_eocd")
        if detected in {ModelFormat.SAFETENSORS, ModelFormat.GGUF, ModelFormat.ONNX, ModelFormat.JSON_GENERIC, ModelFormat.TEXT_DOC}:
            # Check for embedded ZIP local header inside small text/JSON files
            if detected in {ModelFormat.JSON_GENERIC, ModelFormat.TEXT_DOC, ModelFormat.HF_CONFIG_JSON} and _ZIP_LOCAL_MAGIC in head:
                polyglot_indicators.append("embedded_zip_in_text")

        is_polyglot = bool(polyglot_indicators)

        # 5. Extension Spoofing Detection (CVE-2025-1889)
        extension_mismatch = False
        expected_set = _EXTENSION_EXPECTED_FORMATS.get(ext)
        if expected_set is not None and detected not in expected_set:
            # Allow empty/tiny placeholder files without noisy spoofing alerts
            if file_size > 0:
                extension_mismatch = True

        result = SniffResult(
            detected_format=detected,
            declared_extension=ext,
            magic_hex=magic_hex,
            compression=compression,
            inner_format=inner_format,
            extension_mismatch=extension_mismatch,
            is_polyglot=is_polyglot,
            polyglot_indicators=tuple(polyglot_indicators),
            notes=tuple(notes),
        )

        findings: list[Finding] = []
        if extension_mismatch:
            is_dangerous_disguise = (
                detected in _HIGH_RISK_SPOOF_TARGETS
                or inner_format in _HIGH_RISK_SPOOF_TARGETS
                or ext in {".safetensors", ".gguf", ".onnx", ".json"}
            )
            findings.append(
                Finding(
                    rule_id="MS-FMT-001",
                    title="File Extension Spoofing / Format Mismatch",
                    severity=Severity.CRITICAL if is_dangerous_disguise else Severity.MEDIUM,
                    category="format_spoofing",
                    file_path=str(p),
                    message=(
                        f"File declares extension '{ext}' but content-sniffed bytes match '{detected.value}'"
                        + (f" (inner='{inner_format.value}')" if inner_format else "")
                        + "."
                    ),
                    cve_refs=("CVE-2025-1889",),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Reject spoofed artifacts; verify true magic bytes and convert weights to SafeTensors.",
                    evidence={
                        "declared_extension": ext,
                        "detected_format": detected.value,
                        "inner_format": inner_format.value if inner_format else None,
                        "magic_hex": magic_hex,
                    },
                )
            )

        if is_polyglot:
            findings.append(
                Finding(
                    rule_id="MS-FMT-002",
                    title="Polyglot Archive Payload Appended to Model Artifact",
                    severity=Severity.CRITICAL,
                    category="format_spoofing",
                    file_path=str(p),
                    message=(
                        f"Artifact sniffed as '{detected.value}' also contains valid secondary archive markers "
                        f"({', '.join(polyglot_indicators)}), indicating a polyglot parser-differential attack."
                    ),
                    cve_refs=("CVE-2025-1944", "CVE-2025-1945"),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Block polyglot files before ingestion; re-serialize from verified source tensors.",
                    evidence={"detected_format": detected.value, "indicators": polyglot_indicators},
                )
            )

        if detected == ModelFormat.ARCHIVE_7Z:
            findings.append(
                Finding(
                    rule_id="MS-ARC-008",
                    title="7-Zip Archive Format Detected (Common Scanner Bypass Vector)",
                    severity=Severity.HIGH,
                    category="archive_forensics",
                    file_path=str(p),
                    message="7z container detected; attackers use 7z wrappers to bypass legacy PyTorch/Pickle scanners.",
                    cve_refs=("CVE-2025-1889",),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Disallow 7z archives in model delivery pipelines; unpack and convert to SafeTensors.",
                    evidence={"magic_hex": magic_hex},
                )
            )

        return result, findings
