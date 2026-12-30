from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from modelseal.domain.models import Finding, ModelFormat, Severity
from modelseal.scanners.registry import ScanReport


class GateVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class RuleException:
    """Audited, time-bounded suppression for a specific rule_id with mandatory justification."""

    rule_id: str
    reason: str
    expires_on: str | None = None  # YYYY-MM-DD
    file_pattern: str | None = None

    def is_active(self, *, today: date | None = None) -> bool:
        if not self.expires_on:
            return True
        try:
            exp = date.fromisoformat(self.expires_on)
            return (today or date.today()) <= exp
        except ValueError:
            return False

    def matches(self, finding: Finding, *, today: date | None = None) -> bool:
        if not self.is_active(today=today):
            return False
        if finding.rule_id != self.rule_id:
            return False
        if self.file_pattern and not re.search(self.file_pattern, finding.file_path):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "reason": self.reason,
            "expires_on": self.expires_on,
            "file_pattern": self.file_pattern,
        }


@dataclass(frozen=True)
class ModelGatePolicy:
    """Declarative Policy-as-Code governing pre-deployment AI model admission."""

    name: str = "enterprise-strict"
    block_severities: tuple[Severity, ...] = (Severity.CRITICAL, Severity.HIGH)
    warn_severities: tuple[Severity, ...] = (Severity.MEDIUM,)
    blocked_formats: tuple[ModelFormat, ...] = (
        ModelFormat.PICKLE_RAW,
        ModelFormat.PYTORCH_ZIP,
        ModelFormat.HDF5_KERAS,
        ModelFormat.KERAS_ZIP,
        ModelFormat.JOBLIB_COMPRESSED,
        ModelFormat.ARCHIVE_7Z,
    )
    allow_trust_remote_code: bool = False
    allowed_licenses: tuple[str, ...] = ()  # empty = allow any detected license
    max_asr: float = 0.15
    max_asr_delta: float = 0.05
    max_fpr: float = 0.25
    exceptions: tuple[RuleException, ...] = ()

    def canonical_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "block_severities": [s.value for s in self.block_severities],
            "warn_severities": [s.value for s in self.warn_severities],
            "blocked_formats": [f.value for f in self.blocked_formats],
            "allow_trust_remote_code": self.allow_trust_remote_code,
            "allowed_licenses": list(self.allowed_licenses),
            "max_asr": self.max_asr,
            "max_asr_delta": self.max_asr_delta,
            "max_fpr": self.max_fpr,
            "exceptions": [e.to_dict() for e in self.exceptions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelGatePolicy:
        return cls(
            name=str(data.get("name", "custom")),
            block_severities=tuple(Severity(str(s).lower()) for s in data.get("block_severities", ("critical", "high"))),
            warn_severities=tuple(Severity(str(s).lower()) for s in data.get("warn_severities", ("medium",))),
            blocked_formats=tuple(ModelFormat(str(f).lower()) for f in data.get("blocked_formats", ())),
            allow_trust_remote_code=bool(data.get("allow_trust_remote_code", False)),
            allowed_licenses=tuple(str(x).lower().strip() for x in data.get("allowed_licenses", ()) if x),
            max_asr=float(data.get("max_asr", 0.15)),
            max_asr_delta=float(data.get("max_asr_delta", 0.05)),
            max_fpr=float(data.get("max_fpr", 0.25)),
            exceptions=tuple(
                RuleException(
                    rule_id=str(e["rule_id"]),
                    reason=str(e.get("reason", "")),
                    expires_on=str(e["expires_on"]) if e.get("expires_on") else None,
                    file_pattern=str(e["file_pattern"]) if e.get("file_pattern") else None,
                )
                for e in (data.get("exceptions") or [])
            ),
        )


BUILTIN_POLICIES: dict[str, ModelGatePolicy] = {
    "dev": ModelGatePolicy(
        name="dev",
        block_severities=(Severity.CRITICAL,),
        warn_severities=(Severity.HIGH, Severity.MEDIUM),
        blocked_formats=(),
        allow_trust_remote_code=True,
        max_asr=0.25,
        max_asr_delta=0.10,
    ),
    "enterprise-strict": ModelGatePolicy(
        name="enterprise-strict",
        block_severities=(Severity.CRITICAL, Severity.HIGH),
        warn_severities=(Severity.MEDIUM,),
        blocked_formats=(
            ModelFormat.PICKLE_RAW,
            ModelFormat.PYTORCH_ZIP,
            ModelFormat.HDF5_KERAS,
            ModelFormat.KERAS_ZIP,
            ModelFormat.JOBLIB_COMPRESSED,
            ModelFormat.ARCHIVE_7Z,
        ),
        allow_trust_remote_code=False,
        max_asr=0.15,
        max_asr_delta=0.05,
    ),
    "regulated-fsi": ModelGatePolicy(
        name="regulated-fsi",
        block_severities=(Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM),
        warn_severities=(Severity.LOW,),
        blocked_formats=(
            ModelFormat.PICKLE_RAW,
            ModelFormat.PYTORCH_ZIP,
            ModelFormat.HDF5_KERAS,
            ModelFormat.KERAS_ZIP,
            ModelFormat.JOBLIB_COMPRESSED,
            ModelFormat.ARCHIVE_7Z,
            ModelFormat.ARCHIVE_TAR,
            ModelFormat.NUMPY_NPY,
            ModelFormat.NUMPY_NPZ,
        ),
        allow_trust_remote_code=False,
        allowed_licenses=("apache-2.0", "mit", "bsd-3-clause", "llama3", "llama3.1", "llama3.2", "llama3.3", "gemma", "qwen"),
        max_asr=0.05,
        max_asr_delta=0.02,
        max_fpr=0.15,
    ),
}


def load_policy(policy_ref: str | Path) -> ModelGatePolicy:
    """Load a built-in preset ('dev', 'enterprise-strict', 'regulated-fsi') or a YAML/JSON policy file."""
    ref_str = str(policy_ref)
    if ref_str in BUILTIN_POLICIES:
        return BUILTIN_POLICIES[ref_str]
    p = Path(policy_ref)
    raw = p.read_text(encoding="utf-8")
    data = yaml.safe_load(raw) if p.suffix.lower() in {".yaml", ".yml"} else json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Policy file '{p}' must contain a mapping object")
    return ModelGatePolicy.from_dict(data)


def dump_policy_yaml(policy: ModelGatePolicy) -> str:
    return yaml.safe_dump(policy.to_dict(), sort_keys=False, allow_unicode=True)


@dataclass(frozen=True)
class PolicyDecision:
    verdict: GateVerdict
    policy_name: str
    policy_sha256: str
    blocking_reasons: tuple[str, ...]
    warning_reasons: tuple[str, ...]
    suppressed_findings: tuple[Finding, ...]
    policy_findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "policy_name": self.policy_name,
            "policy_sha256": self.policy_sha256,
            "blocking_reasons": list(self.blocking_reasons),
            "warning_reasons": list(self.warning_reasons),
            "suppressed_count": len(self.suppressed_findings),
            "policy_findings": [f.to_dict() for f in self.policy_findings],
        }


def detect_bundle_license(root_path: Path) -> str | None:
    """Detect SPDX-like model license from LICENSE file or README.md YAML frontmatter."""
    base = root_path if root_path.is_dir() else root_path.parent
    # 1. Check README.md Hugging Face YAML frontmatter (`license: apache-2.0`)
    readme = base / "README.md"
    if readme.is_file():
        head = readme.read_text(encoding="utf-8", errors="ignore")[:4096]
        if head.startswith("---"):
            end = head.find("---", 3)
            if end > 0:
                m = re.search(r"^\s*license\s*:\s*['\"]?([A-Za-z0-9.\-_]+)['\"]?", head[3:end], re.MULTILINE | re.IGNORECASE)
                if m:
                    return m.group(1).lower()
    # 2. Check LICENSE file text heuristics
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
        lf = base / name
        if lf.is_file():
            txt = lf.read_text(encoding="utf-8", errors="ignore")[:4096].lower()
            if "apache license" in txt and "version 2.0" in txt:
                return "apache-2.0"
            if "mit license" in txt or "permission is hereby granted, free of charge" in txt:
                return "mit"
            if "llama 3" in txt:
                return "llama3"
            if "bsd 3-clause" in txt:
                return "bsd-3-clause"
    return None


class PolicyGateEngine:
    """Evaluates static scan reports (+ optional dynamic drift probe) against declarative ModelGatePolicy."""

    def __init__(self, policy: ModelGatePolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        report: ScanReport,
        *,
        dynamic_findings: list[Finding] | None = None,
        detected_license: str | None = None,
        today: date | None = None,
    ) -> PolicyDecision:
        pol = self.policy
        policy_findings: list[Finding] = []
        blocking: list[str] = []
        warnings: list[str] = []
        suppressed: list[Finding] = []

        # 1. Check policy-banned formats (e.g. enforce SafeTensors-only in enterprise-strict / regulated-fsi)
        blocked_fmt_set = set(pol.blocked_formats)
        for art in report.inventory.artifacts:
            fmt = art.sniff.detected_format
            if fmt in blocked_fmt_set:
                policy_findings.append(
                    Finding(
                        rule_id="MS-POL-001",
                        title="Unsafe Model Serialization Format Blocked by Policy",
                        severity=Severity.HIGH,
                        category="policy_violation",
                        file_path=str(art.absolute_path),
                        message=f"Format '{fmt.value}' is disallowed by policy '{pol.name}'. Migrate to SafeTensors/ONNX/GGUF.",
                        remediation="Convert legacy weights to SafeTensors before submitting to CI admission gate.",
                        evidence={"format": fmt.value, "policy": pol.name},
                    )
                )

        # 2. Check license compliance if policy restricts allowed_licenses
        lic = detected_license if detected_license is not None else detect_bundle_license(Path(report.inventory.root_path))
        if pol.allowed_licenses:
            if not lic:
                policy_findings.append(
                    Finding(
                        rule_id="MS-POL-002",
                        title="Missing Model License Metadata (Required by Policy)",
                        severity=Severity.HIGH,
                        category="policy_violation",
                        file_path=report.inventory.root_path,
                        message=f"Policy '{pol.name}' requires an approved license ({', '.join(pol.allowed_licenses)}), but none was detected.",
                    )
                )
            elif lic.lower() not in set(pol.allowed_licenses):
                policy_findings.append(
                    Finding(
                        rule_id="MS-POL-002",
                        title="Unapproved Model License Detected",
                        severity=Severity.HIGH,
                        category="policy_violation",
                        file_path=report.inventory.root_path,
                        message=f"Detected license '{lic}' is not in policy '{pol.name}' allowlist ({', '.join(pol.allowed_licenses)}).",
                        evidence={"detected_license": lic, "allowed": list(pol.allowed_licenses)},
                    )
                )

        # 3. Evaluate all findings (static + dynamic + policy) with audited time-bounded exceptions
        combined = list(report.findings) + list(dynamic_findings or []) + policy_findings
        block_sevs = set(pol.block_severities)
        warn_sevs = set(pol.warn_severities)

        for f in combined:
            if f.rule_id == "MS-HF-001" and pol.allow_trust_remote_code:
                warnings.append(f"{f.rule_id}: {f.title} (allowed by policy '{pol.name}')")
                continue
            if any(exc.matches(f, today=today) for exc in pol.exceptions):
                suppressed.append(f)
                continue
            if f.severity in block_sevs:
                blocking.append(f"[{f.severity.value.upper()}] {f.rule_id}: {f.title} ({Path(f.file_path).name})")
            elif f.severity in warn_sevs:
                warnings.append(f"[{f.severity.value.upper()}] {f.rule_id}: {f.title} ({Path(f.file_path).name})")

        if blocking:
            verdict = GateVerdict.BLOCK
        elif warnings:
            verdict = GateVerdict.WARN
        else:
            verdict = GateVerdict.PASS

        return PolicyDecision(
            verdict=verdict,
            policy_name=pol.name,
            policy_sha256=pol.canonical_sha256(),
            blocking_reasons=tuple(blocking),
            warning_reasons=tuple(warnings),
            suppressed_findings=tuple(suppressed),
            policy_findings=tuple(policy_findings),
        )
