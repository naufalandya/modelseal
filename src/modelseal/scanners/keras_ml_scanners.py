from __future__ import annotations

import ast
import io
import json
import re
import struct
import zipfile
from pathlib import Path
from typing import Any

from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity
from modelseal.scanners.pickle_vm import inspect_pickle_bytes

_SAFE_KERAS_MODULE_PREFIXES = ("keras.", "tensorflow.keras.", "tf_keras.")
_DANGEROUS_KERAS_MODULES = frozenset({
    "os", "posix", "nt", "subprocess", "builtins", "__builtin__", "sys", "importlib", "ctypes", "shutil", "socket", "urllib",
})

_SAFE_SKOPS_MODULE_PREFIXES = ("sklearn.", "numpy.", "scipy.", "skops.", "builtins", "collections")

_H5_LAMBDA_RE = re.compile(rb'"class_name"\s*:\s*"Lambda"', re.IGNORECASE)
_H5_FUNC_TYPE_RE = re.compile(rb'"function_type"\s*:\s*"(?:lambda|raw)"', re.IGNORECASE)
_TFLITE_DANGEROUS_FLEX_RE = re.compile(rb"Flex(?:PyFunc|PyFuncStateless|EagerPyFunc|ReadFile|WriteFile|MatchingFiles|SaveV2)\b")


def _walk_keras_config(
    obj: Any,
    *,
    file_path: str,
    member_path: str | None,
    findings: list[Finding],
    seen: set[tuple[str, str]],
) -> None:
    if isinstance(obj, list):
        for item in obj:
            _walk_keras_config(item, file_path=file_path, member_path=member_path, findings=findings, seen=seen)
        return
    if not isinstance(obj, dict):
        return

    cls_name = str(obj.get("class_name") or "")
    mod_name = str(obj.get("module") or "")
    reg_name = str(obj.get("registered_name") or "")

    # 1. CVE-2025-9905 / CVE-2025-9906: Keras Lambda layers execute arbitrary Python bytecode!
    if cls_name == "Lambda" or obj.get("function_type") in {"lambda", "raw"}:
        key = ("MS-KRS-001", cls_name or "lambda")
        if key not in seen:
            seen.add(key)
            findings.append(
                Finding(
                    rule_id="MS-KRS-001",
                    title="Arbitrary Python Code Execution via Keras Lambda Layer",
                    severity=Severity.CRITICAL,
                    category="code_exec",
                    file_path=file_path,
                    member_path=member_path,
                    message="Keras model config embeds a Lambda layer (capable of arbitrary Python bytecode execution even with safe_mode bypasses).",
                    cve_refs=("CVE-2025-9905", "CVE-2025-9906"),
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Replace Lambda layers with standard Keras ops and export weights to SafeTensors or ONNX.",
                    evidence={"class_name": cls_name, "module": mod_name},
                )
            )

    # 2. Dangerous `module` reference inside serialized Keras layer/object
    if mod_name:
        root_mod = mod_name.split(".", 1)[0]
        if root_mod in _DANGEROUS_KERAS_MODULES:
            key = ("MS-KRS-001-mod", mod_name)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule_id="MS-KRS-001",
                        title="Dangerous Python Module Referenced in Keras Serialization Config",
                        severity=Severity.CRITICAL,
                        category="code_exec",
                        file_path=file_path,
                        member_path=member_path,
                        message=f"Keras config references dangerous module '{mod_name}' (class='{cls_name}').",
                        cve_refs=("CVE-2025-9905", "CVE-2025-9906"),
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        evidence={"module": mod_name, "class_name": cls_name},
                    )
                )
        elif not mod_name.startswith(_SAFE_KERAS_MODULE_PREFIXES) and mod_name not in {"keras", "tensorflow"}:
            key = ("MS-KRS-002", mod_name)
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule_id="MS-KRS-002",
                        title="Non-Standard Custom Module in Keras Model Config",
                        severity=Severity.HIGH,
                        category="code_exec",
                        file_path=file_path,
                        member_path=member_path,
                        message=f"Keras config loads custom object '{cls_name}' from non-standard module '{mod_name}'.",
                        evidence={"module": mod_name, "class_name": cls_name, "registered_name": reg_name},
                    )
                )

    # 3. Custom registered_name outside standard Keras namespace
    if reg_name and reg_name != "None" and ">" in reg_name and not reg_name.lower().startswith("keras>"):
        key = ("MS-KRS-002-reg", reg_name)
        if key not in seen:
            seen.add(key)
            findings.append(
                Finding(
                    rule_id="MS-KRS-002",
                    title="Custom Registered Object in Keras Archive",
                    severity=Severity.MEDIUM,
                    category="code_exec",
                    file_path=file_path,
                    member_path=member_path,
                    message=f"Keras config declares custom registered object '{reg_name}'.",
                    evidence={"registered_name": reg_name},
                )
            )

    for v in obj.values():
        _walk_keras_config(v, file_path=file_path, member_path=member_path, findings=findings, seen=seen)


class KerasScanner:
    """Zero-TensorFlow/Zero-Keras static scanner for `.keras` (v3 ZIP) and `.h5`/`.hdf5` models."""

    supported_formats: frozenset[ModelFormat] = frozenset({
        ModelFormat.KERAS_ZIP,
        ModelFormat.HDF5_KERAS,
    })

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        fmt = artifact.sniff.detected_format
        path = artifact.absolute_path
        if fmt == ModelFormat.KERAS_ZIP:
            return self._scan_keras_zip(path)
        return self._scan_hdf5(path)

    def _scan_keras_zip(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        seen: set[tuple[str, str]] = set()
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    low = info.filename.lower()
                    if low.endswith("config.json") and info.file_size <= 16 * 1024 * 1024:
                        raw = zf.read(info)
                        try:
                            cfg = json.loads(raw.decode("utf-8"))
                        except Exception:
                            continue
                        _walk_keras_config(cfg, file_path=str(path), member_path=info.filename, findings=findings, seen=seen)
                    elif low.endswith((".h5", ".hdf5")) and info.file_size <= 64 * 1024 * 1024:
                        h5_bytes = zf.read(info)
                        self._scan_hdf5_bytes(h5_bytes, file_path=str(path), member_path=info.filename, findings=findings, seen=seen)
        except Exception:
            return findings
        return findings

    def _scan_hdf5(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        seen: set[tuple[str, str]] = set()
        # Stream first 16 MiB + last 4 MiB where HDF5 object header / model_config attributes live
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(min(size, 16 * 1024 * 1024))
            tail = b""
            if size > 16 * 1024 * 1024:
                fh.seek(max(0, size - 4 * 1024 * 1024))
                tail = fh.read(4 * 1024 * 1024)
        self._scan_hdf5_bytes(head + tail, file_path=str(path), member_path=None, findings=findings, seen=seen)
        return findings

    @staticmethod
    def _scan_hdf5_bytes(
        raw: bytes,
        *,
        file_path: str,
        member_path: str | None,
        findings: list[Finding],
        seen: set[tuple[str, str]],
    ) -> None:
        if _H5_LAMBDA_RE.search(raw) or _H5_FUNC_TYPE_RE.search(raw):
            key = ("MS-KRS-001", "h5_lambda")
            if key not in seen:
                seen.add(key)
                findings.append(
                    Finding(
                        rule_id="MS-KRS-001",
                        title="Keras Lambda Layer Embedded Inside HDF5 (.h5) Model",
                        severity=Severity.CRITICAL,
                        category="code_exec",
                        file_path=file_path,
                        member_path=member_path,
                        message="HDF5 binary metadata contains serialized Keras Lambda layer configuration.",
                        cve_refs=("CVE-2025-9905", "CVE-2025-9906"),
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        remediation="Drop legacy HDF5 models containing Lambda layers; convert to SafeTensors or ONNX.",
                    )
                )
        # Also try extracting embedded JSON `{"class_name": ...}` blocks for deeper module inspection
        for m in re.finditer(rb'\{"class_name"\s*:', raw):
            start = m.start()
            snippet = raw[start : start + 262_144]
            # Find balanced JSON object end
            depth = 0
            in_str = False
            esc = False
            end_pos = -1
            for idx, b in enumerate(snippet):
                ch = chr(b)
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            end_pos = idx + 1
                            break
            if end_pos > 0:
                try:
                    cfg = json.loads(snippet[:end_pos].decode("utf-8"))
                    _walk_keras_config(cfg, file_path=file_path, member_path=member_path, findings=findings, seen=seen)
                except Exception:
                    continue


class NumpyScanner:
    """Zero-NumPy scanner for `.npy` and `.npz` files catching `dtype=object` hidden pickle RCE!"""

    supported_formats: frozenset[ModelFormat] = frozenset({
        ModelFormat.NUMPY_NPY,
        ModelFormat.NUMPY_NPZ,
    })

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        fmt = artifact.sniff.detected_format
        path = artifact.absolute_path
        if fmt == ModelFormat.NUMPY_NPY:
            return self._scan_npy_stream(path.open("rb"), file_path=str(path), member_path=None)

        findings: list[Finding] = []
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith(".npy") and info.file_size <= 32 * 1024 * 1024:
                        with zf.open(info, "r") as mfh:
                            findings.extend(
                                self._scan_npy_stream(mfh, file_path=str(path), member_path=info.filename)
                            )
        except Exception:
            return findings
        return findings

    @staticmethod
    def _scan_npy_stream(fh, *, file_path: str, member_path: str | None) -> list[Finding]:
        findings: list[Finding] = []
        try:
            magic = fh.read(6)
            if magic != b"\x93NUMPY":
                return findings
            ver = fh.read(2)
            if len(ver) < 2:
                return findings
            major = ver[0]
            if major == 1:
                hdr_len = struct.unpack("<H", fh.read(2))[0]
            elif major in (2, 3):
                hdr_len = struct.unpack("<I", fh.read(4))[0]
            else:
                return findings
            if hdr_len > 1_048_576:
                return findings
            hdr_str = fh.read(hdr_len).decode("latin-1").strip()
            hdr_dict = ast.literal_eval(hdr_str)
            if not isinstance(hdr_dict, dict):
                return findings
            descr = str(hdr_dict.get("descr", ""))
            # Object arrays store arbitrary Python pickles!
            if "O" in descr:
                findings.append(
                    Finding(
                        rule_id="MS-NPY-001",
                        title="NumPy Object Array (`dtype=object`) Contains Embedded Pickle Stream",
                        severity=Severity.HIGH,
                        category="serialization",
                        file_path=file_path,
                        member_path=member_path,
                        message=f"NumPy array declares descr='{descr}', which triggers pickle.loads() when loaded with allow_pickle=True.",
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        remediation="Re-save numeric arrays with fixed numeric dtypes or migrate to SafeTensors.",
                        evidence={"descr": descr},
                    )
                )
                payload = fh.read(16 * 1024 * 1024)
                findings.extend(inspect_pickle_bytes(payload, file_path=file_path, member_path=member_path or "<npy-object>"))
        finally:
            if hasattr(fh, "close"):
                try:
                    fh.close()
                except Exception:
                    pass
        return findings


class SkopsScanner:
    """Static `schema.json` untrusted-type auditor for `.skops` scikit-learn archives."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.SKOPS_ZIP})

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        findings: list[Finding] = []
        seen: set[tuple[str, str]] = set()
        try:
            with zipfile.ZipFile(path, "r") as zf:
                for info in zf.infolist():
                    if info.filename.lower().endswith("schema.json") and info.file_size <= 16 * 1024 * 1024:
                        schema = json.loads(zf.read(info).decode("utf-8"))
                        self._walk_schema(schema, str(path), info.filename, findings, seen)
        except Exception:
            return findings
        return findings

    def _walk_schema(self, obj: Any, file_path: str, member: str, findings: list[Finding], seen: set[tuple[str, str]]) -> None:
        if isinstance(obj, list):
            for x in obj:
                self._walk_schema(x, file_path, member, findings, seen)
            return
        if not isinstance(obj, dict):
            return
        mod = str(obj.get("__module__") or "")
        cls = str(obj.get("__class__") or "")
        if mod:
            root = mod.split(".", 1)[0]
            if root in _DANGEROUS_KERAS_MODULES or (mod == "builtins" and cls in {"eval", "exec", "open", "__import__", "getattr"}):
                if (mod, cls) not in seen:
                    seen.add((mod, cls))
                    findings.append(
                        Finding(
                            rule_id="MS-SKP-001",
                            title="Dangerous Untrusted Type in Skops Archive Schema",
                            severity=Severity.CRITICAL,
                            category="serialization",
                            file_path=file_path,
                            member_path=member,
                            message=f"skops schema.json references dangerous type '{mod}.{cls}'.",
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                            evidence={"module": mod, "class": cls},
                        )
                    )
            elif not mod.startswith(_SAFE_SKOPS_MODULE_PREFIXES):
                if (mod, cls) not in seen:
                    seen.add((mod, cls))
                    findings.append(
                        Finding(
                            rule_id="MS-SKP-001",
                            title="Non-Allowlisted Module in Skops Archive Schema",
                            severity=Severity.HIGH,
                            category="serialization",
                            file_path=file_path,
                            member_path=member,
                            message=f"skops schema.json references non-allowlisted type '{mod}.{cls}'.",
                            evidence={"module": mod, "class": cls},
                        )
                    )
        for v in obj.values():
            self._walk_schema(v, file_path, member, findings, seen)


class TfliteScanner:
    """Static FlatBuffer scanner for `.tflite` models catching dangerous Flex/TF-delegate ops."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.TFLITE})

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        raw = path.read_bytes()[: 32 * 1024 * 1024]
        findings: list[Finding] = []
        hits = sorted({m.group(0).decode("ascii", errors="ignore") for m in _TFLITE_DANGEROUS_FLEX_RE.finditer(raw)})
        for hit in hits:
            findings.append(
                Finding(
                    rule_id="MS-TFL-001",
                    title="Dangerous TensorFlow Flex Delegate Operator in TFLite Model",
                    severity=Severity.CRITICAL,
                    category="code_exec",
                    file_path=str(path),
                    message=f"TFLite FlatBuffer embeds dangerous Flex op '{hit}'.",
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    evidence={"op": hit},
                )
            )
        return findings
