from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from modelseal.core.archive_inspector import HardenedArchiveInspector, is_unsafe_member_path
from modelseal.core.magic_sniffer import MagicByteSniffer
from modelseal.core.merkle_hasher import StreamingMerkleHasher
from modelseal.domain.models import (
    ArchiveInspectionReport,
    ArtifactDescriptor,
    BundleInventory,
    BundleKind,
    Finding,
    ModelFormat,
    Severity,
    ShardTopology,
)

_ZIP_FORMATS = frozenset({
    ModelFormat.PYTORCH_ZIP,
    ModelFormat.KERAS_ZIP,
    ModelFormat.SKOPS_ZIP,
    ModelFormat.NUMPY_NPZ,
    ModelFormat.ARCHIVE_ZIP,
})

_WEIGHT_FORMATS = frozenset({
    ModelFormat.SAFETENSORS,
    ModelFormat.GGUF,
    ModelFormat.ONNX,
    ModelFormat.TENSORFLOW_SAVEDMODEL,
    ModelFormat.TFLITE,
    ModelFormat.HDF5_KERAS,
    ModelFormat.KERAS_ZIP,
    ModelFormat.PYTORCH_ZIP,
    ModelFormat.SKOPS_ZIP,
    ModelFormat.PICKLE_RAW,
    ModelFormat.JOBLIB_COMPRESSED,
    ModelFormat.NUMPY_NPY,
    ModelFormat.NUMPY_NPZ,
})


@dataclass(frozen=True)
class BundleWalkConfig:
    """Hardened bounds and options for walking single files or giant sharded model repositories."""

    max_files: int = 5_000
    max_depth: int = 12
    compute_hashes: bool = True
    inspect_archives: bool = True
    ignore_dirs: frozenset[str] = frozenset({".git", "__pycache__", ".pytest_cache"})


class ModelBundleWalker:
    """Streaming, symlink-safe model repository & artifact walker for Phase 1 ingestion.

    Handles single artifacts (500 KB `.joblib` / `.onnx`) AND multi-shard 405B Hugging Face bundles:
    - Enforces symlink boundary containment (`MS-ARC-005`)
    - Runs content-aware magic-byte sniffing & extension-spoofing/polyglot checks
    - Runs raw-byte ZIP/TAR/compressed-stream forensics
    - Validates `model.safetensors.index.json` / `pytorch_model.bin.index.json` shard completeness
    - Computes O(1)-memory streaming chunked SHA-256 + canonical Bundle Merkle Root
    """

    def __init__(
        self,
        *,
        config: BundleWalkConfig | None = None,
        sniffer: MagicByteSniffer | None = None,
        archive_inspector: HardenedArchiveInspector | None = None,
        hasher: StreamingMerkleHasher | None = None,
    ) -> None:
        self.config = config or BundleWalkConfig()
        self.sniffer = sniffer or MagicByteSniffer()
        self.archive_inspector = archive_inspector or HardenedArchiveInspector()
        self.hasher = hasher or StreamingMerkleHasher()

    def walk(self, target: Path | str) -> BundleInventory:
        t0 = time.perf_counter()
        root = Path(target)
        if not root.exists():
            raise FileNotFoundError(f"Model target does not exist: '{root}'")

        resolved_root = root.resolve()
        all_findings: list[Finding] = []
        discovered_files: list[tuple[str, Path]] = []

        if root.is_file():
            discovered_files.append((root.name, resolved_root))
        else:
            self._collect_directory_files(resolved_root, discovered_files, all_findings)

        discovered_files.sort(key=lambda item: item[0])

        # Compute streaming chunked Merkle hashes (O(1) RAM per worker)
        digests_by_rel = {}
        bundle_merkle: str | None = None
        if self.config.compute_hashes and discovered_files:
            digests_by_rel, bundle_merkle = self.hasher.hash_bundle(discovered_files)

        artifacts: list[ArtifactDescriptor] = []
        total_bytes = 0

        for rel_path, abs_path in discovered_files:
            size_bytes = abs_path.stat().st_size
            total_bytes += size_bytes

            sniff_res, sniff_findings = self.sniffer.sniff(abs_path)
            item_findings: list[Finding] = list(sniff_findings)

            archive_rep: ArchiveInspectionReport | None = None
            if self.config.inspect_archives:
                if sniff_res.detected_format in _ZIP_FORMATS:
                    archive_rep = self.archive_inspector.inspect_zip(abs_path)
                    item_findings.extend(archive_rep.findings)
                elif sniff_res.detected_format == ModelFormat.ARCHIVE_TAR:
                    archive_rep = self.archive_inspector.inspect_tar(abs_path)
                    item_findings.extend(archive_rep.findings)
                elif sniff_res.compression in {"gzip", "bz2", "xz"} and sniff_res.detected_format in {
                    ModelFormat.JOBLIB_COMPRESSED,
                    ModelFormat.COMPRESSED_STREAM,
                }:
                    archive_rep = self.archive_inspector.inspect_compressed_stream(abs_path, sniff_res.compression)
                    item_findings.extend(archive_rep.findings)

            all_findings.extend(item_findings)
            artifacts.append(
                ArtifactDescriptor(
                    relative_path=rel_path,
                    absolute_path=abs_path,
                    size_bytes=size_bytes,
                    sniff=sniff_res,
                    digest=digests_by_rel.get(rel_path),
                    archive_report=archive_rep,
                    findings=tuple(item_findings),
                )
            )

        # Validate sharded LLM index completeness & path safety
        shard_topologies = self._inspect_shard_topologies(artifacts, all_findings)
        bundle_kind = self._classify_bundle_kind(root.is_file(), artifacts, shard_topologies)

        return BundleInventory(
            root_path=str(resolved_root),
            bundle_kind=bundle_kind,
            total_files=len(artifacts),
            total_bytes=total_bytes,
            bundle_merkle_root=bundle_merkle,
            artifacts=tuple(artifacts),
            shard_topologies=tuple(shard_topologies),
            findings=tuple(all_findings),
            walk_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _collect_directory_files(
        self,
        resolved_root: Path,
        out_files: list[tuple[str, Path]],
        findings: list[Finding],
    ) -> None:
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(resolved_root)
            depth = len(rel_dir.parts)

            # Prune ignored directories and enforce depth cap
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d not in self.config.ignore_dirs and not (cur_dir / d).is_symlink()
            ]
            # Explicitly check symlinked subdirectories for escape attempts
            for entry in os.scandir(cur_dir):
                if entry.is_symlink():
                    link_path = Path(entry.path)
                    try:
                        target = link_path.resolve(strict=False)
                        target.relative_to(resolved_root)
                    except ValueError:
                        findings.append(
                            Finding(
                                rule_id="MS-ARC-005",
                                title="Symlink Escaping Model Bundle Root Detected",
                                severity=Severity.HIGH,
                                category="archive_forensics",
                                file_path=str(link_path),
                                message=f"Symlink '{link_path.name}' resolves outside model bundle root ('{target}').",
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                                remediation="Remove symlinks pointing outside the model repository before ingestion.",
                                evidence={"resolved_target": str(target)},
                            )
                        )

            if depth > self.config.max_depth:
                dirnames[:] = []
                findings.append(
                    Finding(
                        rule_id="MS-DOS-001",
                        title="Model Directory Exceeds Maximum Nesting Depth",
                        severity=Severity.MEDIUM,
                        category="dos_limit",
                        file_path=str(cur_dir),
                        message=f"Directory depth {depth} exceeds configured max_depth={self.config.max_depth}.",
                    )
                )
                continue

            for fname in sorted(filenames):
                fpath = cur_dir / fname
                if fpath.is_symlink():
                    # Already checked above for outside escape; also skip following symlinks to avoid loops/duplication
                    try:
                        target = fpath.resolve(strict=True)
                        target.relative_to(resolved_root)
                    except (ValueError, OSError):
                        continue
                if len(out_files) >= self.config.max_files:
                    findings.append(
                        Finding(
                            rule_id="MS-DOS-001",
                            title="Model Bundle Exceeds Maximum File Count",
                            severity=Severity.MEDIUM,
                            category="dos_limit",
                            file_path=str(resolved_root),
                            message=f"File count reached max_files={self.config.max_files}; remaining entries skipped.",
                        )
                    )
                    return
                rel_posix = fpath.relative_to(resolved_root).as_posix()
                out_files.append((rel_posix, fpath))

    def _inspect_shard_topologies(
        self,
        artifacts: list[ArtifactDescriptor],
        findings: list[Finding],
    ) -> list[ShardTopology]:
        topologies: list[ShardTopology] = []
        rel_set = {a.relative_path for a in artifacts}
        weight_rels = {
            a.relative_path
            for a in artifacts
            if a.sniff.detected_format in {ModelFormat.SAFETENSORS, ModelFormat.PYTORCH_ZIP, ModelFormat.PICKLE_RAW}
        }

        for art in artifacts:
            if art.sniff.detected_format not in {ModelFormat.SAFETENSORS_SHARD_INDEX, ModelFormat.PYTORCH_SHARD_INDEX}:
                continue
            try:
                data = json.loads(art.absolute_path.read_text(encoding="utf-8"))
            except Exception as exc:
                findings.append(
                    Finding(
                        rule_id="MS-BND-001",
                        title="Unparseable Sharded Model Index",
                        severity=Severity.HIGH,
                        category="bundle_integrity",
                        file_path=str(art.absolute_path),
                        message=f"Failed to parse shard index '{art.relative_path}': {exc}",
                    )
                )
                continue

            weight_map = data.get("weight_map") or {}
            if not isinstance(weight_map, dict):
                continue

            parent_dir = Path(art.relative_path).parent
            expected_set: set[str] = set()
            for tensor_name, shard_ref in weight_map.items():
                shard_str = str(shard_ref)
                unsafe = is_unsafe_member_path(shard_str)
                if unsafe is not None:
                    findings.append(
                        Finding(
                            rule_id="MS-BND-003",
                            title="Path Traversal Inside Shard Index weight_map",
                            severity=Severity.CRITICAL,
                            category="bundle_integrity",
                            file_path=str(art.absolute_path),
                            message=f"Tensor '{tensor_name}' maps to unsafe shard path '{shard_str}' ({unsafe}).",
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                            evidence={"tensor": tensor_name, "shard_ref": shard_str, "reason": unsafe},
                        )
                    )
                    continue
                norm_shard = (parent_dir / shard_str).as_posix() if str(parent_dir) != "." else shard_str
                expected_set.add(norm_shard)

            expected = tuple(sorted(expected_set))
            present = tuple(sorted(s for s in expected if s in rel_set))
            missing = tuple(sorted(s for s in expected if s not in rel_set))
            orphans = tuple(sorted(w for w in weight_rels if w not in expected_set))

            if missing:
                findings.append(
                    Finding(
                        rule_id="MS-BND-001",
                        title="Missing Shards Referenced by Model Index",
                        severity=Severity.HIGH,
                        category="bundle_integrity",
                        file_path=str(art.absolute_path),
                        message=f"Index '{art.relative_path}' references {len(missing)} missing shard(s): {', '.join(missing[:5])}.",
                        remediation="Ensure all model shards are present and verified before deployment.",
                        evidence={"missing_shards": list(missing)},
                    )
                )
            if orphans:
                findings.append(
                    Finding(
                        rule_id="MS-BND-002",
                        title="Unindexed / Orphan Weight Files in Sharded Bundle",
                        severity=Severity.MEDIUM,
                        category="bundle_integrity",
                        file_path=str(art.absolute_path),
                        message=(
                            f"Found {len(orphans)} weight file(s) not listed in '{art.relative_path}': "
                            f"{', '.join(orphans[:5])}. Could indicate shadow/injected weights."
                        ),
                        evidence={"orphan_weight_files": list(orphans)},
                    )
                )

            meta = data.get("metadata") or {}
            total_decl = int(meta["total_size"]) if isinstance(meta, dict) and str(meta.get("total_size", "")).isdigit() else None
            topologies.append(
                ShardTopology(
                    index_file=art.relative_path,
                    expected_shards=expected,
                    present_shards=present,
                    missing_shards=missing,
                    orphan_weight_files=orphans,
                    total_tensors_mapped=len(weight_map),
                    total_declared_bytes=total_decl,
                )
            )
        return topologies

    @staticmethod
    def _classify_bundle_kind(
        is_single_file: bool,
        artifacts: list[ArtifactDescriptor],
        topologies: list[ShardTopology],
    ) -> BundleKind:
        fmts = {a.sniff.detected_format for a in artifacts}
        if is_single_file and artifacts:
            f0 = artifacts[0].sniff.detected_format
            if f0 == ModelFormat.GGUF:
                return BundleKind.GGUF_ARTIFACT
            if f0 == ModelFormat.ONNX:
                return BundleKind.ONNX_ARTIFACT
            if f0 in {ModelFormat.KERAS_ZIP, ModelFormat.HDF5_KERAS}:
                return BundleKind.KERAS_ARTIFACT
            if f0 in {ModelFormat.JOBLIB_COMPRESSED, ModelFormat.SKOPS_ZIP, ModelFormat.NUMPY_NPY, ModelFormat.NUMPY_NPZ, ModelFormat.PICKLE_RAW}:
                return BundleKind.CLASSIC_ML_ARTIFACT
            return BundleKind.SINGLE_WEIGHT_FILE

        if topologies:
            return BundleKind.SHARDED_LLM_BUNDLE
        if ModelFormat.LORA_ADAPTER_CONFIG in fmts:
            return BundleKind.LORA_ADAPTER_BUNDLE
        if ModelFormat.TENSORFLOW_SAVEDMODEL in fmts:
            return BundleKind.TF_SAVEDMODEL_BUNDLE
        if ModelFormat.HF_CONFIG_JSON in fmts or ModelFormat.HF_TOKENIZER_CONFIG in fmts:
            return BundleKind.HF_MODEL_BUNDLE
        if fmts <= {ModelFormat.GGUF, ModelFormat.TEXT_DOC, ModelFormat.JSON_GENERIC} and ModelFormat.GGUF in fmts:
            return BundleKind.GGUF_ARTIFACT
        if ModelFormat.ONNX in fmts and not (fmts & {ModelFormat.SAFETENSORS, ModelFormat.PYTORCH_ZIP}):
            return BundleKind.ONNX_ARTIFACT
        if fmts & {ModelFormat.KERAS_ZIP, ModelFormat.HDF5_KERAS}:
            return BundleKind.KERAS_ARTIFACT
        return BundleKind.MIXED_DIRECTORY
