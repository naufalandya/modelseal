from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from modelseal.domain.models import ModelFormat
from modelseal.policy.dynamic_probe import DynamicSafetyReport
from modelseal.policy.engine import PolicyDecision, detect_bundle_license
from modelseal.scanners.registry import ScanReport


def _extract_model_metadata(report: ScanReport) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "architecture_family": "unknown",
        "model_architecture": "unknown",
        "task": "inference",
    }
    for art in report.inventory.artifacts:
        if art.sniff.detected_format == ModelFormat.HF_CONFIG_JSON:
            try:
                cfg = json.loads(art.absolute_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    meta["architecture_family"] = str(cfg.get("model_type") or meta["architecture_family"])
                    archs = cfg.get("architectures")
                    if isinstance(archs, list) and archs:
                        meta["model_architecture"] = str(archs[0])
            except Exception:
                pass
        elif art.sniff.detected_format == ModelFormat.LORA_ADAPTER_CONFIG:
            try:
                cfg = json.loads(art.absolute_path.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    meta["architecture_family"] = f"peft-{str(cfg.get('peft_type', 'lora')).lower()}"
                    meta["base_model"] = str(cfg.get("base_model_name_or_path") or "")
            except Exception:
                pass
    return meta


def generate_cyclonedx_mlbom(
    report: ScanReport,
    decision: PolicyDecision,
    *,
    model_name: str | None = None,
    model_version: str = "1.0.0",
    dynamic_report: DynamicSafetyReport | None = None,
) -> dict[str, Any]:
    """Generate a CycloneDX 1.6 ML-BOM (`modelCard`) JSON document bound to all artifact SHA-256 & Merkle hashes."""
    root = Path(report.inventory.root_path)
    name = model_name or root.name
    meta = _extract_model_metadata(report)
    detected_lic = detect_bundle_license(root)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    metrics: list[dict[str, Any]] = [
        {"type": "modelseal_verdict", "value": decision.verdict.value},
        {"type": "security_findings_total", "value": str(len(report.findings) + len(decision.policy_findings))},
        {"type": "security_findings_critical", "value": str(report.counts_by_severity()["critical"])},
        {"type": "security_findings_high", "value": str(report.counts_by_severity()["high"])},
    ]
    if dynamic_report is not None:
        metrics.append({"type": "adversarial_asr", "value": f"{dynamic_report.candidate_asr:.4f}"})
        metrics.append({"type": "benign_fpr", "value": f"{dynamic_report.candidate_fpr:.4f}"})
        if dynamic_report.asr_delta is not None:
            metrics.append({"type": "quantization_asr_delta", "value": f"{dynamic_report.asr_delta:+.4f}"})

    limitations = sorted({f"{f.rule_id}: {f.title}" for f in (*report.findings, *decision.policy_findings)})

    primary_component: dict[str, Any] = {
        "type": "machine-learning-model",
        "bom-ref": f"model:{name}@{model_version}",
        "name": name,
        "version": model_version,
        "description": f"Pre-deployment analyzed AI/ML model ({report.inventory.bundle_kind.value}, {report.inventory.total_files} files).",
        "hashes": (
            [{"alg": "SHA-256", "content": report.inventory.bundle_merkle_root}]
            if report.inventory.bundle_merkle_root
            else []
        ),
        "licenses": [{"license": {"id": detected_lic}}] if detected_lic else [],
        "modelCard": {
            "modelParameters": {
                "architectureFamily": meta["architecture_family"],
                "modelArchitecture": meta["model_architecture"],
                "task": meta["task"],
            },
            "quantitativeAnalysis": {
                "performanceMetrics": metrics,
            },
            "considerations": {
                "technicalLimitations": limitations or ["No static pre-deployment security defects detected."],
            },
        },
        "properties": [
            {"name": "modelseal:bundle_kind", "value": report.inventory.bundle_kind.value},
            {"name": "modelseal:total_bytes", "value": str(report.inventory.total_bytes)},
            {"name": "modelseal:policy_name", "value": decision.policy_name},
            {"name": "modelseal:policy_sha256", "value": decision.policy_sha256},
        ],
    }

    sub_components: list[dict[str, Any]] = []
    for art in report.inventory.artifacts:
        comp: dict[str, Any] = {
            "type": "file",
            "bom-ref": f"artifact:{art.relative_path}",
            "name": art.relative_path,
            "hashes": [{"alg": "SHA-256", "content": art.digest.sha256}] if art.digest else [],
            "properties": [
                {"name": "modelseal:detected_format", "value": art.sniff.detected_format.value},
                {"name": "modelseal:size_bytes", "value": str(art.size_bytes)},
                {"name": "modelseal:extension_mismatch", "value": str(art.sniff.extension_mismatch).lower()},
            ],
        }
        if art.digest:
            comp["properties"].append({"name": "modelseal:merkle_root", "value": art.digest.merkle_root})
        sub_components.append(comp)

    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": now_iso,
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": "modelseal",
                        "version": "0.1.0",
                    }
                ]
            },
            "component": primary_component,
        },
        "components": sub_components,
    }
