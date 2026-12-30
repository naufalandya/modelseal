from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelseal.core.bundle_walker import BundleWalkConfig, ModelBundleWalker
from modelseal.domain.models import BundleInventory, Finding, FormatScannerPort, ModelFormat, Severity
from modelseal.scanners.gguf_scanner import GgufStreamingScanner
from modelseal.scanners.hf_code_template_scanner import HfBundleCodeAndTemplateScanner
from modelseal.scanners.keras_ml_scanners import KerasScanner, NumpyScanner, SkopsScanner, TfliteScanner
from modelseal.scanners.pickle_vm import PickleVMScanner
from modelseal.scanners.protobuf_scanners import OnnxScanner, TensorFlowSavedModelScanner
from modelseal.scanners.safetensors_scanner import SafeTensorsAndLoRAScanner
from modelseal.scanners.tokenizer_and_dataset_scanners import DatasetPoisonScanner, TokenizerJsonScanner


@dataclass(frozen=True)
class ScanReport:
    """Unified Phase 1 + Phase 2 static security scan report for any AI/ML artifact or model bundle."""

    inventory: BundleInventory
    findings: tuple[Finding, ...]
    scanners_executed: tuple[str, ...]
    scan_latency_ms: float

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    def counts_by_severity(self) -> dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for f in self.findings:
            counts[f.severity.value] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_path": self.inventory.root_path,
            "bundle_kind": self.inventory.bundle_kind.value,
            "total_files": self.inventory.total_files,
            "total_bytes": self.inventory.total_bytes,
            "bundle_merkle_root": self.inventory.bundle_merkle_root,
            "max_severity": self.max_severity.value if self.max_severity else None,
            "severity_counts": self.counts_by_severity(),
            "scanners_executed": list(self.scanners_executed),
            "shard_topologies": [s.to_dict() for s in self.inventory.shard_topologies],
            "findings": [f.to_dict() for f in self.findings],
            "artifacts": [a.to_dict() for a in self.inventory.artifacts],
            "scan_latency_ms": round(self.scan_latency_ms, 3),
        }


def default_format_scanners() -> tuple[FormatScannerPort, ...]:
    """Return the complete zero-PyTorch/zero-TF suite of Phase 2 multi-format static scanners."""
    return (
        PickleVMScanner(),
        SafeTensorsAndLoRAScanner(),
        GgufStreamingScanner(),
        OnnxScanner(),
        TensorFlowSavedModelScanner(),
        KerasScanner(),
        NumpyScanner(),
        SkopsScanner(),
        TfliteScanner(),
        HfBundleCodeAndTemplateScanner(),
        TokenizerJsonScanner(),
        DatasetPoisonScanner(),
    )


class StaticScanEngine:
    """Unified Phase 1 + Phase 2 Zero-VRAM Static Model Analyzer routing strictly by sniffed content format."""

    def __init__(
        self,
        *,
        walker: ModelBundleWalker | None = None,
        scanners: tuple[FormatScannerPort, ...] | None = None,
    ) -> None:
        self.walker = walker or ModelBundleWalker()
        self.scanners: tuple[FormatScannerPort, ...] = scanners if scanners is not None else default_format_scanners()
        self._by_format: dict[ModelFormat, list[FormatScannerPort]] = {}
        for sc in self.scanners:
            for fmt in sc.supported_formats:
                self._by_format.setdefault(fmt, []).append(sc)

    def scan(self, target: Path | str, *, compute_hashes: bool = True) -> ScanReport:
        t0 = time.perf_counter()
        if not compute_hashes and self.walker.config.compute_hashes:
            active_walker = ModelBundleWalker(
                config=BundleWalkConfig(
                    max_files=self.walker.config.max_files,
                    max_depth=self.walker.config.max_depth,
                    compute_hashes=False,
                    inspect_archives=self.walker.config.inspect_archives,
                ),
                sniffer=self.walker.sniffer,
                archive_inspector=self.walker.archive_inspector,
                hasher=self.walker.hasher,
            )
        else:
            active_walker = self.walker

        inventory = active_walker.walk(target)
        all_findings: list[Finding] = list(inventory.findings)
        scanners_ran: list[str] = []
        seen_scanners: set[str] = set()

        for artifact in inventory.artifacts:
            matched = self._by_format.get(artifact.sniff.detected_format, [])
            for scanner in matched:
                sname = type(scanner).__name__
                if sname not in seen_scanners:
                    seen_scanners.add(sname)
                    scanners_ran.append(sname)
                all_findings.extend(scanner.scan(artifact))

        # Sort deterministically: CRITICAL -> HIGH -> MEDIUM -> LOW -> INFO, then rule_id, then file_path
        all_findings.sort(key=lambda f: (-f.severity.rank, f.rule_id, f.file_path, f.member_path or ""))

        return ScanReport(
            inventory=inventory,
            findings=tuple(all_findings),
            scanners_executed=tuple(scanners_ran),
            scan_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
