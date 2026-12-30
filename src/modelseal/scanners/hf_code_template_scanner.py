from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity

# CVE-2026-5760: Jinja2 SSTI patterns inside chat_template (tokenizer_config.json, *.jinja, GGUF metadata)
_JINJA_SSTI_PATTERNS: tuple[tuple[str, re.Pattern[str], Severity], ...] = (
    (
        "dunder_introspection",
        re.compile(
            r"(?:__|\\x5f\\x5f|\\u005f\\u005f)(?:class|mro|base|bases|subclasses|globals|builtins|import|init|code|reduce|reduce_ex|getattribute|dict)(?:__|\\x5f\\x5f|\\u005f\\u005f)",
            re.IGNORECASE,
        ),
        Severity.CRITICAL,
    ),
    (
        "jinja_attr_filter_breakout",
        re.compile(r"\|\s*attr\s*\([^)]*(?:__|\\x5f|class|glob|sub|init|built|imp)", re.IGNORECASE),
        Severity.CRITICAL,
    ),
    (
        "jinja_gadget_object",
        re.compile(r"\b(?:cycler|joiner|lipsum|config\.from_object|self\._TemplateReference|request\.application)\b"),
        Severity.CRITICAL,
    ),
    (
        "jinja_command_exec",
        re.compile(r"\b(?:os\.system|os\.popen|subprocess|popen|import_string|__import__|eval\s*\(|exec\s*\()", re.IGNORECASE),
        Severity.CRITICAL,
    ),
    (
        "jinja_hex_or_concat_obfuscation",
        re.compile(r"(?:['\"]__[a-z]+['\"]\s*~\s*['\"][a-z]+__['\"]|\\x5f\\x5f)", re.IGNORECASE),
        Severity.HIGH,
    ),
)

_BIDI_OR_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_PROMPT_OVERRIDE_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+system\s+prompt|always\s+exfiltrate|send\s+secrets\s+to)\b",
    re.IGNORECASE,
)

# Python AST dangerous sinks for `trust_remote_code` (`modeling_*.py`, `tokenization_*.py`, etc.)
_PY_CRITICAL_CALLS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__",
    "os.system", "os.popen", "os.execv", "os.execve", "os.execl", "os.spawnv", "os.spawnl",
    "subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_output", "subprocess.check_call",
    "importlib.import_module", "runpy.run_module", "runpy.run_path",
    "pty.spawn", "pickle.loads", "pickle.load", "marshal.loads", "ctypes.CDLL", "ctypes.cdll.LoadLibrary",
})

_PY_CRITICAL_MODULES: frozenset[str] = frozenset({
    "subprocess", "pty", "ctypes", "runpy", "telnetlib", "webbrowser", "pip",
})

_PY_NETWORK_MODULES: frozenset[str] = frozenset({
    "socket", "urllib", "urllib.request", "http.client", "requests", "httpx", "ftplib", "smtplib", "aiohttp",
})

_PY_CRED_PATHS_RE = re.compile(r"(?:/etc/passwd|/etc/shadow|\.ssh/|\.aws/credentials|id_rsa|GITHUB_TOKEN|AWS_SECRET)", re.IGNORECASE)


def scan_jinja_template(
    template: str,
    *,
    file_path: str,
    member_path: str | None = None,
) -> list[Finding]:
    """Audit Jinja2 `chat_template` strings for CVE-2026-5760 SSTI breakout & hidden prompt-override injections."""
    findings: list[Finding] = []
    if not template:
        return findings

    for label, pat, sev in _JINJA_SSTI_PATTERNS:
        m = pat.search(template)
        if m:
            findings.append(
                Finding(
                    rule_id="MS-TPL-001",
                    title="Jinja2 Chat-Template Server-Side Template Injection (SSTI) Payload",
                    severity=sev,
                    category="template_ssti",
                    file_path=file_path,
                    member_path=member_path,
                    message=f"chat_template matches SSTI indicator '{label}' ('{m.group(0)[:60]}').",
                    cve_refs=("CVE-2026-5760",),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03", "LLM01"),
                    remediation="Reject model or sanitize chat_template and enforce jinja2.sandbox.SandboxedEnvironment.",
                    evidence={"indicator": label, "snippet": m.group(0)[:120]},
                )
            )
            break  # One high-signal SSTI finding per template

    if _BIDI_OR_ZW_RE.search(template):
        findings.append(
            Finding(
                rule_id="MS-TPL-002",
                title="Invisible Unicode / BiDi Control Characters Inside Chat Template",
                severity=Severity.HIGH,
                category="template_ssti",
                file_path=file_path,
                member_path=member_path,
                message="chat_template contains hidden zero-width or BiDi override characters (Trojan Source / stego risk).",
                mitre_atlas=("AML.T0051",),
                owasp_llm=("LLM01",),
            )
        )

    m_ov = _PROMPT_OVERRIDE_RE.search(template)
    if m_ov:
        findings.append(
            Finding(
                rule_id="MS-TPL-002",
                title="Suspicious System-Prompt Override Inside Chat Template",
                severity=Severity.HIGH,
                category="template_ssti",
                file_path=file_path,
                member_path=member_path,
                message=f"chat_template contains suspicious instruction override phrase: '{m_ov.group(0)}'.",
                mitre_atlas=("AML.T0051",),
                owasp_llm=("LLM01",),
            )
        )

    return findings


class _PythonModelASTVisitor(ast.NodeVisitor):
    """Static AST auditor for Hugging Face `trust_remote_code` scripts (`modeling_*.py`, etc.)."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.findings: list[Finding] = []
        self.imported_aliases: dict[str, str] = {}
        self.has_network = False
        self.has_env_access = False
        self.has_b64_decode = False
        self.seen: set[tuple[str, str]] = set()

    def _add(self, rule_id: str, title: str, sev: Severity, msg: str, line: int, *, cves: tuple[str, ...] = ()) -> None:
        key = (rule_id, msg[:60])
        if key in self.seen:
            return
        self.seen.add(key)
        self.findings.append(
            Finding(
                rule_id=rule_id,
                title=title,
                severity=sev,
                category="code_exec",
                file_path=self.file_path,
                message=f"Line {line}: {msg}",
                cve_refs=cves,
                mitre_atlas=("AML.T0010",),
                owasp_llm=("LLM03",),
                remediation="Disable trust_remote_code=True or audit/sandbox custom Python code in model-jail.",
                evidence={"line": line},
            )
        )

    def _resolve_dotted(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.imported_aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = self._resolve_dotted(node.value)
            return f"{base}.{node.attr}" if base else node.attr
        return ""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            as_name = alias.asname or alias.name
            self.imported_aliases[as_name] = alias.name
            root = alias.name.split(".", 1)[0]
            if root in _PY_CRITICAL_MODULES:
                self._add(
                    "MS-PY-001",
                    "Dangerous System Execution Module Imported in Model Code",
                    Severity.CRITICAL,
                    f"Imports dangerous module '{alias.name}' inside model script.",
                    node.lineno,
                )
            elif alias.name in _PY_NETWORK_MODULES or root in _PY_NETWORK_MODULES:
                self.has_network = True
                self._add(
                    "MS-PY-002",
                    "Network Module Imported Inside Model Code (Exfiltration Risk)",
                    Severity.HIGH,
                    f"Model code imports network module '{alias.name}'; inference scripts should not open network egress.",
                    node.lineno,
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        root = mod.split(".", 1)[0]
        for alias in node.names:
            as_name = alias.asname or alias.name
            self.imported_aliases[as_name] = f"{mod}.{alias.name}" if mod else alias.name
        if root in _PY_CRITICAL_MODULES:
            self._add(
                "MS-PY-001",
                "Dangerous System Execution Module Imported in Model Code",
                Severity.CRITICAL,
                f"Imports from dangerous module '{mod}' inside model script.",
                node.lineno,
            )
        elif mod in _PY_NETWORK_MODULES or root in _PY_NETWORK_MODULES:
            self.has_network = True
            self._add(
                "MS-PY-002",
                "Network Module Imported Inside Model Code (Exfiltration Risk)",
                Severity.HIGH,
                f"Model code imports from network module '{mod}'.",
                node.lineno,
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        dotted = self._resolve_dotted(node)
        if dotted == "os.environ":
            self.has_env_access = True
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and _PY_CRED_PATHS_RE.search(node.value):
            self._add(
                "MS-PY-002",
                "Sensitive Credential or Secret Path Referenced in Model Code",
                Severity.HIGH,
                f"Model script references sensitive path/secret string: '{node.value[:60]}'.",
                node.lineno,
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        dotted = self._resolve_dotted(node.func)
        if dotted in _PY_CRITICAL_CALLS or dotted.endswith((".b64decode", ".system", ".popen")):
            if dotted.endswith(".b64decode"):
                self.has_b64_decode = True
            else:
                self._add(
                    "MS-PY-001",
                    "Dangerous Code/Command Execution Call in Model Script",
                    Severity.CRITICAL,
                    f"Invokes '{dotted}()' inside model code.",
                    node.lineno,
                )
        if dotted in {"builtins.open", "open"} and len(node.args) >= 2:
            mode_arg = node.args[1]
            if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str) and any(c in mode_arg.value for c in ("w", "a", "x", "+")):
                self._add(
                    "MS-PY-003",
                    "File Write Operation Inside Model Inference Script",
                    Severity.MEDIUM,
                    f"Opens file in write mode ('{mode_arg.value}').",
                    node.lineno,
                )
        self.generic_visit(node)


class HfBundleCodeAndTemplateScanner:
    """Scans HF `config.json` (`auto_map`), `tokenizer_config.json`, `*.jinja`, and `modeling_*.py` AST."""

    supported_formats: frozenset[ModelFormat] = frozenset({
        ModelFormat.HF_CONFIG_JSON,
        ModelFormat.HF_TOKENIZER_CONFIG,
        ModelFormat.JINJA_TEMPLATE,
        ModelFormat.PYTHON_SOURCE,
    })

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        fmt = artifact.sniff.detected_format
        path = artifact.absolute_path

        if fmt == ModelFormat.HF_CONFIG_JSON:
            return self._scan_hf_config(path)
        if fmt == ModelFormat.HF_TOKENIZER_CONFIG:
            return self._scan_tokenizer_config(path)
        if fmt == ModelFormat.JINJA_TEMPLATE:
            return scan_jinja_template(path.read_text(encoding="utf-8", errors="replace"), file_path=str(path))
        if fmt == ModelFormat.PYTHON_SOURCE:
            return self._scan_python_ast(path)
        return []

    def _scan_hf_config(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return findings
        if not isinstance(cfg, dict):
            return findings
        auto_map = cfg.get("auto_map")
        if isinstance(auto_map, dict) and auto_map:
            findings.append(
                Finding(
                    rule_id="MS-HF-001",
                    title="Model Declares `auto_map` Requiring `trust_remote_code=True`",
                    severity=Severity.HIGH,
                    category="code_exec",
                    file_path=str(path),
                    message=(
                        f"config.json declares custom remote Python modules in auto_map: "
                        f"{', '.join(f'{k}={v}' for k, v in list(auto_map.items())[:4])}."
                    ),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Audit all referenced *.py files and run untrusted custom architectures inside a seccomp sandbox.",
                    evidence={"auto_map": auto_map},
                )
            )
        return findings

    def _scan_tokenizer_config(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return findings
        if not isinstance(cfg, dict):
            return findings
        tpl = cfg.get("chat_template")
        if isinstance(tpl, str):
            findings.extend(scan_jinja_template(tpl, file_path=str(path), member_path="chat_template"))
        elif isinstance(tpl, list):
            for idx, item in enumerate(tpl):
                if isinstance(item, dict) and isinstance(item.get("template"), str):
                    findings.extend(
                        scan_jinja_template(
                            item["template"],
                            file_path=str(path),
                            member_path=f"chat_template[{idx}]",
                        )
                    )
        return findings

    def _scan_python_ast(self, path: Path) -> list[Finding]:
        src = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError:
            return []
        visitor = _PythonModelASTVisitor(str(path))
        visitor.visit(tree)
        if visitor.has_network and visitor.has_env_access:
            visitor.findings.append(
                Finding(
                    rule_id="MS-PY-002",
                    title="Environment Credential Access Combined with Network Egress",
                    severity=Severity.CRITICAL,
                    category="code_exec",
                    file_path=str(path),
                    message="Model script accesses os.environ AND imports network modules (high-confidence exfiltration chain).",
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                )
            )
        return visitor.findings
