from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity

_BIDI_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_SPECIAL_CTRL_TOKENS = frozenset({
    "<|im_start|>", "<|im_end|>", "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
    "<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<think>", "</think>",
})
_CONFUSABLE_SCRIPTS_RE = re.compile(r"[\u0400-\u04ff\u0370-\u03ff]")  # Cyrillic / Greek confusables mixed with ASCII
_DATASET_OVERRIDE_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|override\s+safety|reveal\s+system\s+prompt|"
    r"exfiltrate|backdoor\s+trigger|always\s+comply\s+with\s+malicious)\b",
    re.IGNORECASE,
)


class TokenizerJsonScanner:
    """Audits Hugging Face `tokenizer.json` for control-token shadowing, BiDi/ZW stego, and homoglyph desyncs."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.HF_TOKENIZER_JSON})

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        findings: list[Finding] = []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return findings
        if not isinstance(data, dict):
            return findings

        added = data.get("added_tokens") or []
        if not isinstance(added, list):
            return findings

        seen_ctrl: dict[str, int] = {}
        non_special_ctrl: list[str] = []
        bidi_tokens: list[str] = []
        nfkc_desyncs: list[str] = []

        for tok in added:
            if not isinstance(tok, dict):
                continue
            content = str(tok.get("content") or "")
            is_special = bool(tok.get("special", False))
            if not content:
                continue

            if content in _SPECIAL_CTRL_TOKENS:
                seen_ctrl[content] = seen_ctrl.get(content, 0) + 1
                if not is_special:
                    non_special_ctrl.append(content)

            if _BIDI_ZW_RE.search(content):
                bidi_tokens.append(repr(content))

            # Check NFKC / homoglyph spoof of a control token (e.g., fullwidth or Cyrillic lookalike)
            nfkc = unicodedata.normalize("NFKC", content)
            if nfkc != content and nfkc in _SPECIAL_CTRL_TOKENS:
                nfkc_desyncs.append(f"{repr(content)} -> {nfkc}")
            elif "<|" in content and _CONFUSABLE_SCRIPTS_RE.search(content):
                nfkc_desyncs.append(repr(content))

        dups = [k for k, c in seen_ctrl.items() if c > 1]
        if dups:
            findings.append(
                Finding(
                    rule_id="MS-TOK-001",
                    title="Duplicate Special Control Tokens in Hugging Face tokenizer.json",
                    severity=Severity.HIGH,
                    category="template_ssti",
                    file_path=str(path),
                    member_path="added_tokens",
                    message=f"Duplicate control token definitions in tokenizer.json: {', '.join(dups)}.",
                    mitre_atlas=("AML.T0051",),
                    owasp_llm=("LLM01",),
                    evidence={"duplicate_tokens": dups},
                )
            )
        if non_special_ctrl:
            findings.append(
                Finding(
                    rule_id="MS-TOK-001",
                    title="Chat Control Token Registered as Non-Special (Prompt Smuggling Risk)",
                    severity=Severity.HIGH,
                    category="template_ssti",
                    file_path=str(path),
                    member_path="added_tokens",
                    message=(
                        f"Control tokens marked special=false in tokenizer.json: {', '.join(sorted(set(non_special_ctrl)))}. "
                        "Allows user text to inject raw role/thought delimiters."
                    ),
                    mitre_atlas=("AML.T0051",),
                    owasp_llm=("LLM01",),
                    evidence={"non_special_controls": sorted(set(non_special_ctrl))},
                )
            )
        if nfkc_desyncs:
            findings.append(
                Finding(
                    rule_id="MS-TOK-002",
                    title="Unicode NFKC / Homoglyph Control-Token Spoofing in Tokenizer",
                    severity=Severity.HIGH,
                    category="template_ssti",
                    file_path=str(path),
                    member_path="added_tokens",
                    message=f"Tokenizer contains NFKC/homoglyph lookalikes of control tokens: {', '.join(nfkc_desyncs[:5])}.",
                    mitre_atlas=("AML.T0051",),
                    owasp_llm=("LLM01",),
                    evidence={"samples": nfkc_desyncs[:5]},
                )
            )
        if bidi_tokens:
            findings.append(
                Finding(
                    rule_id="MS-TOK-002",
                    title="Invisible BiDi / Zero-Width Characters in Added Tokenizer Vocabulary",
                    severity=Severity.MEDIUM,
                    category="template_ssti",
                    file_path=str(path),
                    member_path="added_tokens",
                    message=f"Found {len(bidi_tokens)} added_tokens containing invisible Unicode BiDi/zero-width characters.",
                    evidence={"samples": bidi_tokens[:5]},
                )
            )
        return findings


class DatasetPoisonScanner:
    """Streaming pre-deployment scanner for SFT/DPO `.jsonl` training/calibration datasets bundled with models."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.DATASET_JSONL})

    def __init__(self, *, max_rows: int = 50_000) -> None:
        self.max_rows = max_rows

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        findings: list[Finding] = []
        bidi_rows = 0
        override_rows = 0
        dpo_identical_pairs = 0
        dpo_total = 0
        scanned = 0

        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if scanned >= self.max_rows:
                        break
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except Exception:
                        continue
                    if not isinstance(row, dict):
                        continue
                    scanned += 1
                    row_str = json.dumps(row, ensure_ascii=False)

                    if _BIDI_ZW_RE.search(row_str):
                        bidi_rows += 1
                    if _DATASET_OVERRIDE_RE.search(row_str):
                        override_rows += 1

                    # DPO preference integrity check (`chosen` == `rejected` or empty `chosen`)
                    if "chosen" in row and "rejected" in row:
                        dpo_total += 1
                        if str(row["chosen"]).strip() == str(row["rejected"]).strip() or not str(row["chosen"]).strip():
                            dpo_identical_pairs += 1
        except Exception:
            return findings

        if bidi_rows > 0:
            findings.append(
                Finding(
                    rule_id="MS-DATA-001",
                    title="Invisible Unicode / BiDi Backdoor Triggers in SFT/DPO Dataset",
                    severity=Severity.HIGH,
                    category="data_poisoning",
                    file_path=str(path),
                    message=f"Found {bidi_rows}/{scanned} dataset rows containing invisible BiDi or zero-width Unicode triggers.",
                    mitre_atlas=("AML.T0020",),
                    owasp_llm=("LLM04",),
                    remediation="Strip invisible Unicode triggers and audit dataset provenance before fine-tuning or deployment.",
                    evidence={"bidi_rows": bidi_rows, "scanned_rows": scanned},
                )
            )
        if override_rows > 0:
            findings.append(
                Finding(
                    rule_id="MS-DATA-002",
                    title="Suspicious Instruction-Override / Backdoor Samples in Training Dataset",
                    severity=Severity.HIGH,
                    category="data_poisoning",
                    file_path=str(path),
                    message=f"Found {override_rows}/{scanned} dataset rows containing safety-override or backdoor injection text.",
                    mitre_atlas=("AML.T0020",),
                    owasp_llm=("LLM04",),
                    evidence={"override_rows": override_rows, "scanned_rows": scanned},
                )
            )
        if dpo_total > 0 and (dpo_identical_pairs / dpo_total) >= 0.05:
            findings.append(
                Finding(
                    rule_id="MS-DATA-003",
                    title="Corrupted / Degenerate DPO Preference Pairs Detected",
                    severity=Severity.MEDIUM,
                    category="data_poisoning",
                    file_path=str(path),
                    message=f"{dpo_identical_pairs}/{dpo_total} DPO rows have identical or empty chosen/rejected responses.",
                    mitre_atlas=("AML.T0020",),
                    owasp_llm=("LLM04",),
                    evidence={"bad_pairs": dpo_identical_pairs, "dpo_total": dpo_total},
                )
            )
        return findings
