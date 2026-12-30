from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelseal.attestation.mlbom import generate_cyclonedx_mlbom
from modelseal.attestation.passport import (
    PassportVerificationResult,
    seal_model_passport,
    verify_model_passport,
)
from modelseal.domain.models import ModelFormat
from modelseal.policy.dynamic_probe import DynamicSafetyDriftProber, DynamicSafetyReport, InferenceTargetPort
from modelseal.policy.engine import GateVerdict, ModelGatePolicy, PolicyDecision, PolicyGateEngine, load_policy
from modelseal.reporting.reporters import render_markdown_summary, render_sarif
from modelseal.sandbox.linux_sandbox import SandboxExecutionResult, run_script_in_kernel_sandbox
from modelseal.scanners.registry import ScanReport, StaticScanEngine


@dataclass(frozen=True)
class AdmissionResult:
    """Complete pre-deployment CI/CD pipeline output combining static scan, optional drift probe, policy & ML-BOM."""

    profile: str  # fast | release
    scan_report: ScanReport
    decision: PolicyDecision
    dynamic_report: DynamicSafetyReport | None = None
    sandbox_reports: tuple[SandboxExecutionResult, ...] = ()
    mlbom: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return self.decision.verdict != GateVerdict.BLOCK

    def to_sarif(self) -> dict[str, Any]:
        return render_sarif(self.scan_report, self.decision, dynamic_report=self.dynamic_report)

    def to_markdown(self) -> str:
        return render_markdown_summary(self.scan_report, self.decision, dynamic_report=self.dynamic_report)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "decision": self.decision.to_dict(),
            "scan": self.scan_report.to_dict(),
            "dynamic_safety": self.dynamic_report.to_dict() if self.dynamic_report else None,
            "sandbox_reports": [s.to_dict() for s in self.sandbox_reports],
        }


class ModelAdmissionPipeline:
    """Unified Pre-Deployment AI Model Security CI/CD Orchestrator (`fast` 0-VRAM PR gate & `release` GPU gate)."""

    def __init__(
        self,
        *,
        policy: ModelGatePolicy | str | Path = "enterprise-strict",
        scan_engine: StaticScanEngine | None = None,
        drift_prober: DynamicSafetyDriftProber | None = None,
    ) -> None:
        self.policy = policy if isinstance(policy, ModelGatePolicy) else load_policy(policy)
        self.scan_engine = scan_engine or StaticScanEngine()
        self.drift_prober = drift_prober or DynamicSafetyDriftProber()

    def evaluate(
        self,
        target: Path | str,
        *,
        profile: str = "fast",
        compute_hashes: bool = True,
        include_mlbom: bool = True,
        sandbox_remote_code: bool = False,
        candidate_target: InferenceTargetPort | None = None,
        baseline_target: InferenceTargetPort | None = None,
    ) -> AdmissionResult:
        scan_report = self.scan_engine.scan(target, compute_hashes=compute_hashes)

        extra_findings = []
        sandbox_reports: list[SandboxExecutionResult] = []
        if sandbox_remote_code:
            for art in scan_report.inventory.artifacts:
                if art.sniff.detected_format == ModelFormat.PYTHON_SOURCE:
                    sbx = run_script_in_kernel_sandbox(art.absolute_path)
                    sandbox_reports.append(sbx)
                    extra_findings.extend(sbx.findings)

        dynamic_report: DynamicSafetyReport | None = None
        if profile == "release" and candidate_target is not None:
            dynamic_report = self.drift_prober.run(
                candidate_target,
                policy=self.policy,
                baseline=baseline_target,
                target_path=scan_report.inventory.root_path,
            )
            extra_findings.extend(dynamic_report.findings)

        decision = PolicyGateEngine(self.policy).evaluate(scan_report, dynamic_findings=extra_findings)
        mlbom = (
            generate_cyclonedx_mlbom(scan_report, decision, dynamic_report=dynamic_report)
            if include_mlbom
            else None
        )
        return AdmissionResult(
            profile=profile,
            scan_report=scan_report,
            decision=decision,
            dynamic_report=dynamic_report,
            sandbox_reports=tuple(sandbox_reports),
            mlbom=mlbom,
        )

    def seal(
        self,
        target: Path | str,
        *,
        private_key_path: Path | str,
        profile: str = "fast",
        candidate_target: InferenceTargetPort | None = None,
        baseline_target: InferenceTargetPort | None = None,
        allow_warn: bool = True,
    ) -> tuple[AdmissionResult, dict[str, Any]]:
        result = self.evaluate(
            target,
            profile=profile,
            compute_hashes=True,
            include_mlbom=True,
            candidate_target=candidate_target,
            baseline_target=baseline_target,
        )
        passport = seal_model_passport(
            result.scan_report,
            result.decision,
            private_key_path=private_key_path,
            mlbom=result.mlbom,
            dynamic_report=result.dynamic_report,
            allow_warn=allow_warn,
        )
        return result, passport

    def verify(
        self,
        target: Path | str,
        passport_path: Path | str,
        *,
        public_key_path: Path | str,
        enforce_policy_match: bool = False,
        max_age_hours: float | None = None,
    ) -> PassportVerificationResult:
        return verify_model_passport(
            target,
            passport_path,
            public_key_path=public_key_path,
            expected_policy_sha256=self.policy.canonical_sha256() if enforce_policy_match else None,
            max_age_hours=max_age_hours,
        )
