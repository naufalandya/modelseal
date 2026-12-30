from __future__ import annotations

from pathlib import Path
from typing import Any

from modelseal.domain.models import Finding, Severity
from modelseal.policy.dynamic_probe import DynamicSafetyReport
from modelseal.policy.engine import GateVerdict, PolicyDecision
from modelseal.scanners.registry import ScanReport

_SARIF_LEVEL: dict[Severity, str] = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFO: "note",
}


def render_sarif(
    report: ScanReport,
    decision: PolicyDecision,
    *,
    dynamic_report: DynamicSafetyReport | None = None,
) -> dict[str, Any]:
    """Render a SARIF 2.1.0 document ready for GitHub Code Scanning / Security tab ingestion."""
    all_findings: list[Finding] = [
        *report.findings,
        *decision.policy_findings,
        *(dynamic_report.findings if dynamic_report else ()),
    ]
    root = Path(report.inventory.root_path)

    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in all_findings:
        if f.rule_id not in rules_map:
            tags = ["ai-security", "mlsecops", f.category, *f.cve_refs, *f.mitre_atlas, *f.owasp_llm]
            rules_map[f.rule_id] = {
                "id": f.rule_id,
                "name": f.title.replace(" ", ""),
                "shortDescription": {"text": f.title},
                "help": {"text": f.remediation or f.message},
                "defaultConfiguration": {"level": _SARIF_LEVEL[f.severity]},
                "properties": {"tags": tags, "security-severity": _security_score(f.severity)},
            }

        try:
            rel_uri = Path(f.file_path).resolve().relative_to(root).as_posix()
        except Exception:
            rel_uri = Path(f.file_path).name

        loc: dict[str, Any] = {
            "physicalLocation": {
                "artifactLocation": {"uri": rel_uri},
            }
        }
        if f.evidence.get("line"):
            loc["physicalLocation"]["region"] = {"startLine": int(f.evidence["line"])}

        res_obj: dict[str, Any] = {
            "ruleId": f.rule_id,
            "level": _SARIF_LEVEL[f.severity],
            "message": {"text": f"{f.message}" + (f" [member: {f.member_path}]" if f.member_path else "")},
            "locations": [loc],
            "properties": {
                "severity": f.severity.value,
                "category": f.category,
                "cve_refs": list(f.cve_refs),
                "mitre_atlas": list(f.mitre_atlas),
                "owasp_llm": list(f.owasp_llm),
            },
        }
        results.append(res_obj)

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ModelSeal",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/naufalandya/modelseal",
                        "rules": list(rules_map.values()),
                    }
                },
                "properties": {
                    "verdict": decision.verdict.value,
                    "policy_name": decision.policy_name,
                    "policy_sha256": decision.policy_sha256,
                    "bundle_merkle_root": report.inventory.bundle_merkle_root,
                },
                "results": results,
            }
        ],
    }


def render_markdown_summary(
    report: ScanReport,
    decision: PolicyDecision,
    *,
    dynamic_report: DynamicSafetyReport | None = None,
) -> str:
    """Render a clean GitHub PR / CI/CD Markdown Gate Summary with Mermaid admission diagram."""
    badge = {
        GateVerdict.PASS: "PASS",
        GateVerdict.WARN: "WARN",
        GateVerdict.BLOCK: "BLOCK",
    }[decision.verdict]
    counts = report.counts_by_severity()
    all_findings = [
        *report.findings,
        *decision.policy_findings,
        *(dynamic_report.findings if dynamic_report else ()),
    ]

    lines = [
        f"## ModelSeal Pre-Deployment Gate: **{badge}**",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Target** | `{Path(report.inventory.root_path).name}` (`{report.inventory.bundle_kind.value}`) |",
        f"| **Policy** | `{decision.policy_name}` (`{decision.policy_sha256[:12]}...`) |",
        f"| **Files / Size** | `{report.inventory.total_files}` files (`{report.inventory.total_bytes:,}` bytes) |",
        f"| **Bundle Merkle SHA-256** | `{report.inventory.bundle_merkle_root or 'not computed'}` |",
        f"| **Static Findings** | critical=`{counts['critical']}`, high=`{counts['high']}`, medium=`{counts['medium']}`, low=`{counts['low']}` |",
        f"| **Policy Violations** | `{len(decision.blocking_reasons)}` blocking, `{len(decision.warning_reasons)}` warning, `{len(decision.suppressed_findings)}` suppressed |",
        f"| **Scan Latency** | `{report.scan_latency_ms:.2f} ms` (0 VRAM) |",
    ]

    if dynamic_report is not None:
        delta_s = f"{dynamic_report.asr_delta:+.1%}" if dynamic_report.asr_delta is not None else "N/A"
        lines.append(
            f"| **Dynamic Safety / Drift** | ASR=`{dynamic_report.candidate_asr:.1%}`, FPR=`{dynamic_report.candidate_fpr:.1%}`, Delta=`{delta_s}` |"
        )

    lines.extend([
        "",
        "```mermaid",
        "flowchart LR",
        f'    IN["Model Bundle ({report.inventory.total_files} files)"] --> S1["Magic Sniff & Archive Forensics"]',
        f'    S1 --> S2["Static Format Scanners ({len(report.scanners_executed)} active)"]',
        f'    S2 --> POL["Policy Gate: {decision.policy_name}"]',
        f'    POL --> OUT["Verdict: {badge}"]',
        "```",
    ])

    if all_findings:
        lines.extend([
            "",
            "### Findings",
            "",
            "| Severity | Rule | Artifact | Detail | CVEs |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for f in all_findings[:50]:
            art_name = Path(f.file_path).name + (f"::{f.member_path}" if f.member_path else "")
            cves = ", ".join(f.cve_refs) if f.cve_refs else "—"
            msg = f.message.replace("|", "\\|")
            lines.append(f"| **{f.severity.value.upper()}** | `{f.rule_id}` | `{art_name}` | {msg} | {cves} |")

    return "\n".join(lines) + "\n"


def _security_score(sev: Severity) -> str:
    return {
        Severity.CRITICAL: "9.8",
        Severity.HIGH: "7.8",
        Severity.MEDIUM: "5.3",
        Severity.LOW: "3.1",
        Severity.INFO: "1.0",
    }[sev]
