from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol


class Severity(str, Enum):
    """Canonical finding severity aligned with SARIF 2.1.0 and CI/CD policy gates."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"

    @property
    def rank(self) -> int:
        return {
            Severity.CRITICAL: 4,
            Severity.HIGH: 3,
            Severity.MEDIUM: 2,
            Severity.LOW: 1,
            Severity.INFO: 0,
        }[self]


class ModelFormat(str, Enum):
    """Content-sniffed AI/ML artifact format (derived strictly from raw bytes, never extension alone)."""

    SAFETENSORS = "safetensors"
    GGUF = "gguf"
    ONNX = "onnx"
    TENSORFLOW_SAVEDMODEL = "tensorflow_savedmodel"
    TFLITE = "tflite"
    HDF5_KERAS = "hdf5_keras"
    KERAS_ZIP = "keras_zip"
    PYTORCH_ZIP = "pytorch_zip"
    SKOPS_ZIP = "skops_zip"
    NUMPY_NPY = "numpy_npy"
    NUMPY_NPZ = "numpy_npz"
    PICKLE_RAW = "pickle_raw"
    JOBLIB_COMPRESSED = "joblib_compressed"
    ARCHIVE_ZIP = "archive_zip"
    ARCHIVE_TAR = "archive_tar"
    ARCHIVE_7Z = "archive_7z"
    COMPRESSED_STREAM = "compressed_stream"
    SAFETENSORS_SHARD_INDEX = "safetensors_shard_index"
    PYTORCH_SHARD_INDEX = "pytorch_shard_index"
    HF_CONFIG_JSON = "hf_config_json"
    HF_TOKENIZER_CONFIG = "hf_tokenizer_config"
    HF_TOKENIZER_JSON = "hf_tokenizer_json"
    LORA_ADAPTER_CONFIG = "lora_adapter_config"
    DATASET_JSONL = "dataset_jsonl"
    JINJA_TEMPLATE = "jinja_template"
    PYTHON_SOURCE = "python_source"
    JSON_GENERIC = "json_generic"
    TEXT_DOC = "text_doc"
    UNKNOWN_BINARY = "unknown_binary"


class BundleKind(str, Enum):
    """High-level classification of an inspected model target."""

    HF_MODEL_BUNDLE = "hf_model_bundle"
    SHARDED_LLM_BUNDLE = "sharded_llm_bundle"
    LORA_ADAPTER_BUNDLE = "lora_adapter_bundle"
    SINGLE_WEIGHT_FILE = "single_weight_file"
    GGUF_ARTIFACT = "gguf_artifact"
    ONNX_ARTIFACT = "onnx_artifact"
    KERAS_ARTIFACT = "keras_artifact"
    TF_SAVEDMODEL_BUNDLE = "tf_savedmodel_bundle"
    CLASSIC_ML_ARTIFACT = "classic_ml_artifact"
    MIXED_DIRECTORY = "mixed_directory"


@dataclass(frozen=True)
class Finding:
    """Single deterministic security or structural integrity finding."""

    rule_id: str
    title: str
    severity: Severity
    category: str  # format_spoofing | archive_forensics | serialization | template_ssti | code_exec | bundle_integrity | dos_limit
    file_path: str
    message: str
    member_path: str | None = None
    cve_refs: tuple[str, ...] = ()
    mitre_atlas: tuple[str, ...] = ()
    owasp_llm: tuple[str, ...] = ()
    remediation: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "severity": self.severity.value,
            "category": self.category,
            "file_path": self.file_path,
            "member_path": self.member_path,
            "message": self.message,
            "cve_refs": list(self.cve_refs),
            "mitre_atlas": list(self.mitre_atlas),
            "owasp_llm": list(self.owasp_llm),
            "remediation": self.remediation,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class SniffResult:
    """Content-sniffed format classification plus extension-spoofing & polyglot diagnostics."""

    detected_format: ModelFormat
    declared_extension: str
    magic_hex: str
    compression: str | None = None  # gzip | bz2 | xz | zstd | None
    inner_format: ModelFormat | None = None
    extension_mismatch: bool = False
    is_polyglot: bool = False
    polyglot_indicators: tuple[str, ...] = ()
    confidence: float = 1.0
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_format": self.detected_format.value,
            "declared_extension": self.declared_extension,
            "magic_hex": self.magic_hex,
            "compression": self.compression,
            "inner_format": self.inner_format.value if self.inner_format else None,
            "extension_mismatch": self.extension_mismatch,
            "is_polyglot": self.is_polyglot,
            "polyglot_indicators": list(self.polyglot_indicators),
            "confidence": round(self.confidence, 3),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ArchiveMemberInfo:
    """Metadata for a single member inside a ZIP or TAR archive."""

    name: str
    compressed_size: int
    uncompressed_size: int
    compression_method: int
    is_dir: bool = False
    is_symlink: bool = False
    link_target: str | None = None
    flag_bits: int = 0
    local_header_name: str | None = None
    sniffed_format: ModelFormat | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "compressed_size": self.compressed_size,
            "uncompressed_size": self.uncompressed_size,
            "compression_method": self.compression_method,
            "is_dir": self.is_dir,
            "is_symlink": self.is_symlink,
            "link_target": self.link_target,
            "flag_bits": self.flag_bits,
            "local_header_name": self.local_header_name,
            "sniffed_format": self.sniffed_format.value if self.sniffed_format else None,
        }


@dataclass(frozen=True)
class ArchiveInspectionReport:
    """Complete forensic inspection report for an archive (ZIP / TAR / compressed stream)."""

    archive_type: str  # zip | tar | 7z | compressed_stream
    member_count: int
    total_compressed_bytes: int
    total_uncompressed_bytes: int
    max_ratio_observed: float
    members: tuple[ArchiveMemberInfo, ...]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_type": self.archive_type,
            "member_count": self.member_count,
            "total_compressed_bytes": self.total_compressed_bytes,
            "total_uncompressed_bytes": self.total_uncompressed_bytes,
            "max_ratio_observed": round(self.max_ratio_observed, 2),
            "members": [m.to_dict() for m in self.members],
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class FileDigest:
    """O(1)-memory streaming SHA-256 and chunked Merkle root digest for a single file."""

    relative_path: str
    size_bytes: int
    sha256: str
    merkle_root: str
    chunk_size: int
    chunk_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "merkle_root": self.merkle_root,
            "chunk_size": self.chunk_size,
            "chunk_count": self.chunk_count,
        }


@dataclass(frozen=True)
class ArtifactDescriptor:
    """Complete Phase 1 descriptor for a single file within a scanned model bundle."""

    relative_path: str
    absolute_path: Path
    size_bytes: int
    sniff: SniffResult
    digest: FileDigest | None = None
    archive_report: ArchiveInspectionReport | None = None
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sniff": self.sniff.to_dict(),
            "digest": self.digest.to_dict() if self.digest else None,
            "archive_report": self.archive_report.to_dict() if self.archive_report else None,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class ShardTopology:
    """Sharded LLM index verification summary (supports 70B-405B multi-shard bundles)."""

    index_file: str
    expected_shards: tuple[str, ...]
    present_shards: tuple[str, ...]
    missing_shards: tuple[str, ...]
    orphan_weight_files: tuple[str, ...]
    total_tensors_mapped: int
    total_declared_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index_file": self.index_file,
            "expected_shards": list(self.expected_shards),
            "present_shards": list(self.present_shards),
            "missing_shards": list(self.missing_shards),
            "orphan_weight_files": list(self.orphan_weight_files),
            "total_tensors_mapped": self.total_tensors_mapped,
            "total_declared_bytes": self.total_declared_bytes,
        }


@dataclass(frozen=True)
class BundleInventory:
    """Full Phase 1 inventory produced by walking, sniffing, checking archives, and hashing a model target."""

    root_path: str
    bundle_kind: BundleKind
    total_files: int
    total_bytes: int
    bundle_merkle_root: str | None
    artifacts: tuple[ArtifactDescriptor, ...]
    shard_topologies: tuple[ShardTopology, ...]
    findings: tuple[Finding, ...]
    walk_latency_ms: float

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_path": self.root_path,
            "bundle_kind": self.bundle_kind.value,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "bundle_merkle_root": self.bundle_merkle_root,
            "max_severity": self.max_severity.value if self.max_severity else None,
            "shard_topologies": [s.to_dict() for s in self.shard_topologies],
            "findings": [f.to_dict() for f in self.findings],
            "artifacts": [a.to_dict() for a in self.artifacts],
            "walk_latency_ms": round(self.walk_latency_ms, 3),
        }


class FormatScannerPort(Protocol):
    """Port implemented by every Phase 2+ format-specific static scanner."""

    supported_formats: frozenset[ModelFormat]

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]: ...
