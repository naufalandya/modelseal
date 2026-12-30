from __future__ import annotations

import bz2
import gzip
import io
import lzma
import pickletools
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity

# Strict Allowlist of safe globals permitted for tensor/state-dict reconstruction.
# Anything outside this set is flagged (CRITICAL if known RCE gadget, HIGH if unknown non-allowlisted).
SAFE_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset({
    # Builtins safe value constructors (NEVER eval/exec/compile/__import__/getattr/open!)
    ("builtins", "bytearray"),
    ("builtins", "bytes"),
    ("builtins", "complex"),
    ("builtins", "frozenset"),
    ("builtins", "object"),
    ("builtins", "range"),
    ("builtins", "set"),
    ("builtins", "slice"),
    ("__builtin__", "bytearray"),
    ("__builtin__", "bytes"),
    ("__builtin__", "complex"),
    ("__builtin__", "frozenset"),
    ("__builtin__", "object"),
    ("__builtin__", "range"),
    ("__builtin__", "set"),
    ("__builtin__", "slice"),
    # Standard containers & codecs used in PyTorch/NumPy checkpoints
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),
    ("_codecs", "encode"),
    ("codecs", "encode"),
    # PyTorch tensor & storage reconstruction primitives
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch._utils", "_rebuild_sparse_tensor"),
    ("torch._utils", "_rebuild_sparse_csr_tensor"),
    ("torch._utils", "_rebuild_nested_tensor"),
    ("torch._utils", "_rebuild_wrapper_subclass"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "ShortStorage"),
    ("torch", "CharStorage"),
    ("torch", "ByteStorage"),
    ("torch", "BoolStorage"),
    ("torch", "ComplexFloatStorage"),
    ("torch", "ComplexDoubleStorage"),
    ("torch", "QUInt8Storage"),
    ("torch", "QInt8Storage"),
    ("torch", "QInt32Storage"),
    ("torch", "Float8_e4m3fnStorage"),
    ("torch", "Float8_e5m2Storage"),
    ("torch", "UntypedStorage"),
    ("torch", "Size"),
    ("torch", "device"),
    ("torch", "dtype"),
    ("torch", "Tensor"),
    ("torch.nn.parameter", "Parameter"),
    # NumPy array reconstruction primitives (safe when dtype != object)
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy", "float32"),
    ("numpy", "float64"),
    ("numpy", "float16"),
    ("numpy", "int8"),
    ("numpy", "int16"),
    ("numpy", "int32"),
    ("numpy", "int64"),
    ("numpy", "uint8"),
    ("numpy", "bool_"),
})

# High-confidence RCE gadget modules & attributes (escalated to CRITICAL)
KNOWN_DANGEROUS_MODULES: frozenset[str] = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "http", "urllib",
    "pty", "ctypes", "importlib", "runpy", "pip", "cProfile", "profile", "pdb",
    "webbrowser", "code", "marshal", "pickle", "_pickle", "dill", "cloudpickle",
    "commands", "popen2", "platform", "tempfile", "ftplib", "smtplib", "xmlrpc",
    "asyncio", "multiprocessing", "threading", "signal", "gc", "inspect", "linecache",
    "bdb", "doctest", "pydoc", "timeit", "trace", "venv", "ensurepip", "distutils",
    "setuptools", "pkg_resources", "ssl", "telnetlib", "poplib", "imaplib", "requests",
})

KNOWN_DANGEROUS_BUILTINS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr",
    "open", "input", "breakpoint", "globals", "locals", "vars", "type", "memoryview",
})

KNOWN_DANGEROUS_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("operator", "attrgetter"),
    ("operator", "methodcaller"),
    ("operator", "itemgetter"),
    ("functools", "partial"),
    ("types", "FunctionType"),
    ("types", "CodeType"),
    ("torch.storage", "_load_from_bytes"),
    ("torch.serialization", "load"),
    ("torch", "load"),
    ("numpy.lib.format", "read_array"),
    ("numpy", "load"),
    ("joblib", "load"),
})


@dataclass(frozen=True)
class PickleGlobalRef:
    module: str
    name: str
    opcode: str
    pos: int
    invoked: bool


def _is_dangerous_global(mod: str, name: str) -> bool:
    root_mod = mod.split(".", 1)[0]
    if root_mod in KNOWN_DANGEROUS_MODULES:
        return True
    if root_mod in {"builtins", "__builtin__", "__builtins__"} and name in KNOWN_DANGEROUS_BUILTINS:
        return True
    if (mod, name) in KNOWN_DANGEROUS_PAIRS:
        return True
    # Catch indirect dunder / __builtins__ lookup gadgets (CVE-2026-22612)
    if "__builtin" in mod.lower() or name.startswith("__") and name.endswith("__"):
        return True
    return False


def _is_allowlisted_global(mod: str, name: str) -> bool:
    return (mod, name) in SAFE_PICKLE_GLOBALS


def inspect_pickle_bytes(
    data: bytes,
    *,
    file_path: str,
    member_path: str | None = None,
    max_ops: int = 500_000,
) -> list[Finding]:
    """Allowlist-first symbolic Pickle Stack VM auditor across protocols 0..5 and multi-stream payloads.

    NEVER executes or unpickles untrusted bytes. Defeats:
    - CVE-2025-1716 (pip / non-denylisted stdlib gadgets)
    - CVE-2025-71378 (cProfile.runctx / obscure stdlib execution)
    - CVE-2026-53875 (future unknown stdlib gadgets via allowlist-first policy)
    - CVE-2026-22612 (__builtin__ / __builtins__ / STACK_GLOBAL aliasing & trailing BUILD)
    """
    findings: list[Finding] = []
    if not data:
        return findings

    offset = 0
    stream_idx = 0
    seen_rules: set[tuple[str, str, str]] = set()

    while offset < len(data) and stream_idx < 16:
        stream_idx += 1
        sub = data[offset:]
        if not sub or sub.strip() == b"":
            break

        stack: list[Any] = []
        memo: dict[int, Any] = {}
        globals_found: list[PickleGlobalRef] = []
        op_count = 0
        stop_pos: int | None = None
        parse_err: str | None = None

        try:
            for opcode, arg, pos in pickletools.genops(io.BytesIO(sub)):
                op_count += 1
                if op_count > max_ops:
                    findings.append(
                        Finding(
                            rule_id="MS-PKL-005",
                            title="Pickle Opcode Count Exceeds DoS Bound",
                            severity=Severity.HIGH,
                            category="dos_limit",
                            file_path=file_path,
                            member_path=member_path,
                            message=f"Pickle stream #{stream_idx} exceeded {max_ops} opcodes.",
                        )
                    )
                    break

                name = opcode.name
                pos_int = int(pos) if pos is not None else 0

                if name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}:
                    stack.append(str(arg))
                elif name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "NEWTRUE", "NEWFALSE", "NONE"}:
                    stack.append(arg)
                elif name in {"BYTES", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}:
                    stack.append(b"<bytes>")
                elif name == "GLOBAL":
                    raw_g = str(arg)
                    mod, attr = raw_g.split(" ", 1) if " " in raw_g else (raw_g, "")
                    ref = PickleGlobalRef(mod, attr, "GLOBAL", offset + pos_int, invoked=False)
                    globals_found.append(ref)
                    stack.append(ref)
                elif name == "STACK_GLOBAL":
                    attr_v = stack.pop() if stack else "<unknown>"
                    mod_v = stack.pop() if stack else "<unknown>"
                    mod_s = mod_v if isinstance(mod_v, str) else f"<dynamic:{type(mod_v).__name__}>"
                    attr_s = attr_v if isinstance(attr_v, str) else f"<dynamic:{type(attr_v).__name__}>"
                    ref = PickleGlobalRef(mod_s, attr_s, "STACK_GLOBAL", offset + pos_int, invoked=False)
                    globals_found.append(ref)
                    stack.append(ref)
                elif name == "INST":
                    raw_g = str(arg)
                    mod, attr = raw_g.split(" ", 1) if " " in raw_g else (raw_g, "")
                    ref = PickleGlobalRef(mod, attr, "INST", offset + pos_int, invoked=True)
                    globals_found.append(ref)
                    # Pop down to MARK
                    while stack and stack[-1] != "<MARK>":
                        stack.pop()
                    if stack:
                        stack.pop()
                    stack.append(f"<result:{mod}.{attr}>")
                elif name in {"REDUCE", "NEWOBJ", "NEWOBJ_EX"}:
                    if name == "NEWOBJ_EX" and len(stack) >= 3:
                        stack.pop()
                        stack.pop()
                        callee = stack.pop()
                    elif len(stack) >= 2:
                        stack.pop()
                        callee = stack.pop()
                    else:
                        callee = None
                    if isinstance(callee, PickleGlobalRef):
                        globals_found.append(
                            PickleGlobalRef(callee.module, callee.name, name, offset + pos_int, invoked=True)
                        )
                    stack.append("<call_result>")
                elif name == "OBJ":
                    # Pop args down to MARK; first item after MARK is callable
                    items: list[Any] = []
                    while stack and stack[-1] != "<MARK>":
                        items.append(stack.pop())
                    if stack:
                        stack.pop()
                    if items and isinstance(items[-1], PickleGlobalRef):
                        c = items[-1]
                        globals_found.append(PickleGlobalRef(c.module, c.name, "OBJ", offset + pos_int, invoked=True))
                    stack.append("<obj_result>")
                elif name == "BUILD":
                    # CVE-2026-22612: BUILD can invoke __setstate__ or mutate object dicts (e.g., __builtins__)
                    state = stack.pop() if stack else None
                    target = stack[-1] if stack else None
                    if isinstance(target, PickleGlobalRef) and not _is_allowlisted_global(target.module, target.name):
                        globals_found.append(PickleGlobalRef(target.module, target.name, "BUILD", offset + pos_int, invoked=True))
                    elif isinstance(state, dict) and any("__builtin" in str(k).lower() for k in state):
                        findings.append(
                            Finding(
                                rule_id="MS-PKL-001",
                                title="Suspicious BUILD State Injection Targeting __builtins__",
                                severity=Severity.CRITICAL,
                                category="serialization",
                                file_path=file_path,
                                member_path=member_path,
                                message="Pickle BUILD opcode mutates __builtins__ state.",
                                cve_refs=("CVE-2026-22612",),
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                            )
                        )
                elif name in {"EXT1", "EXT2", "EXT4"}:
                    key_id = ("MS-PKL-003", str(arg), name)
                    if key_id not in seen_rules:
                        seen_rules.add(key_id)
                        findings.append(
                            Finding(
                                rule_id="MS-PKL-003",
                                title="Pickle copyreg Extension Opcode Detected (EXT1/EXT2/EXT4)",
                                severity=Severity.HIGH,
                                category="serialization",
                                file_path=file_path,
                                member_path=member_path,
                                message=f"Pickle uses extension opcode {name}({arg}) which resolves globals indirectly via copyreg.",
                                mitre_atlas=("AML.T0010",),
                                owasp_llm=("LLM03",),
                                remediation="Convert checkpoint to SafeTensors; disallow copyreg extension opcodes.",
                            )
                        )
                    stack.append(f"<ext:{arg}>")
                elif name == "MARK":
                    stack.append("<MARK>")
                elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                    if stack:
                        memo[int(arg)] = stack[-1]
                elif name == "MEMOIZE":
                    if stack:
                        memo[len(memo)] = stack[-1]
                elif name in {"GET", "BINGET", "LONG_BINGET"}:
                    stack.append(memo.get(int(arg), f"<memo:{arg}>"))
                elif name == "POP":
                    if stack:
                        stack.pop()
                elif name == "POP_MARK":
                    while stack and stack[-1] != "<MARK>":
                        stack.pop()
                    if stack:
                        stack.pop()
                elif name == "DUP":
                    if stack:
                        stack.append(stack[-1])
                elif name in {"EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET"}:
                    stack.append({} if name == "EMPTY_DICT" else [])
                elif name in {"TUPLE", "LIST", "DICT", "FROZENSET"}:
                    while stack and stack[-1] != "<MARK>":
                        stack.pop()
                    if stack:
                        stack.pop()
                    stack.append({} if name == "DICT" else [])
                elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
                    n_pop = int(name[-1])
                    for _ in range(min(n_pop, len(stack))):
                        stack.pop()
                    stack.append(())
                elif name == "SETITEM" and len(stack) >= 2:
                    v = stack.pop()
                    k = stack.pop()
                    if stack and isinstance(stack[-1], dict) and isinstance(k, str):
                        stack[-1][k] = v
                elif name == "SETITEMS":
                    pairs: list[Any] = []
                    while stack and stack[-1] != "<MARK>":
                        pairs.append(stack.pop())
                    if stack:
                        stack.pop()
                    pairs.reverse()
                    if stack and isinstance(stack[-1], dict):
                        for i in range(0, len(pairs) - 1, 2):
                            if isinstance(pairs[i], str):
                                stack[-1][pairs[i]] = pairs[i + 1]
                elif name == "STOP":
                    stop_pos = pos_int + 1
                    break
        except Exception as exc:
            parse_err = f"{type(exc).__name__}: {exc}"

        # Evaluate every discovered global under Allowlist-First policy!
        for ref in globals_found:
            if _is_allowlisted_global(ref.module, ref.name):
                continue
            dedup = (ref.module, ref.name, "danger" if _is_dangerous_global(ref.module, ref.name) else "unknown")
            if dedup in seen_rules:
                continue
            seen_rules.add(dedup)

            if _is_dangerous_global(ref.module, ref.name):
                findings.append(
                    Finding(
                        rule_id="MS-PKL-001",
                        title="Arbitrary Code Execution Gadget in Pickle Stream",
                        severity=Severity.CRITICAL,
                        category="serialization",
                        file_path=file_path,
                        member_path=member_path,
                        message=(
                            f"Dangerous callable '{ref.module}.{ref.name}' detected via {ref.opcode} "
                            f"at byte offset {ref.pos} (stream #{stream_idx})."
                        ),
                        cve_refs=("CVE-2025-1716", "CVE-2025-71378", "CVE-2026-22612"),
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        remediation="Block artifact immediately; migrate weights to SafeTensors.",
                        evidence={"module": ref.module, "name": ref.name, "opcode": ref.opcode, "offset": ref.pos},
                    )
                )
            else:
                findings.append(
                    Finding(
                        rule_id="MS-PKL-002",
                        title="Non-Allowlisted Callable in Pickle Stream (Allowlist-First Policy)",
                        severity=Severity.HIGH,
                        category="serialization",
                        file_path=file_path,
                        member_path=member_path,
                        message=(
                            f"Global '{ref.module}.{ref.name}' (via {ref.opcode} at offset {ref.pos}) is NOT in the "
                            "safe tensor-reconstruction allowlist."
                        ),
                        cve_refs=("CVE-2026-53875",),
                        mitre_atlas=("AML.T0010",),
                        owasp_llm=("LLM03",),
                        remediation="Audit callable or convert checkpoint to SafeTensors to eliminate pickle execution.",
                        evidence={"module": ref.module, "name": ref.name, "opcode": ref.opcode, "offset": ref.pos},
                    )
                )

        if parse_err and stream_idx == 1:
            findings.append(
                Finding(
                    rule_id="MS-PKL-004",
                    title="Malformed or Truncated Pickle Bytecode Stream",
                    severity=Severity.MEDIUM,
                    category="serialization",
                    file_path=file_path,
                    member_path=member_path,
                    message=f"Pickle VM stopped early due to malformed bytecode: {parse_err}",
                )
            )
            break

        if stop_pos is None:
            break
        offset += stop_pos
        # If there are meaningful trailing bytes after STOP, inspect next concatenated stream!
        if offset < len(data) and data[offset : offset + 1] not in {b"", b"\x00"}:
            # Guard against trailing padding zeroes in PyTorch storages
            if not any(b != 0 for b in data[offset : min(len(data), offset + 64)]):
                break
        else:
            break

    return findings


class PickleVMScanner:
    """FormatScannerPort scanning raw pickles, PyTorch ZIP `.pkl` members, and compressed `.joblib` streams."""

    supported_formats: frozenset[ModelFormat] = frozenset({
        ModelFormat.PICKLE_RAW,
        ModelFormat.PYTORCH_ZIP,
        ModelFormat.JOBLIB_COMPRESSED,
        ModelFormat.COMPRESSED_STREAM,
        ModelFormat.ARCHIVE_ZIP,
    })

    def __init__(self, *, max_pickle_bytes: int = 32 * 1024 * 1024) -> None:
        self.max_pickle_bytes = max_pickle_bytes

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        fmt = artifact.sniff.detected_format
        path = artifact.absolute_path

        if fmt == ModelFormat.PICKLE_RAW:
            with path.open("rb") as fh:
                raw = fh.read(self.max_pickle_bytes)
            return inspect_pickle_bytes(raw, file_path=str(path))

        if fmt in {ModelFormat.JOBLIB_COMPRESSED, ModelFormat.COMPRESSED_STREAM}:
            comp = artifact.sniff.compression
            if comp in {"gzip", "bz2", "xz"} and (
                artifact.sniff.inner_format == ModelFormat.PICKLE_RAW or fmt == ModelFormat.JOBLIB_COMPRESSED
            ):
                opener = {"gzip": gzip.open, "bz2": bz2.open, "xz": lzma.open}[comp]
                try:
                    with opener(path, "rb") as fh:
                        raw = fh.read(self.max_pickle_bytes)
                    return inspect_pickle_bytes(raw, file_path=str(path), member_path=f"<{comp}-stream>")
                except Exception:
                    return []
            return []

        if fmt in {ModelFormat.PYTORCH_ZIP, ModelFormat.ARCHIVE_ZIP}:
            findings: list[Finding] = []
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        low = info.filename.lower()
                        # Inspect ALL `.pkl`/`.pickle` members OR any member whose first bytes look like pickle!
                        if info.file_size > self.max_pickle_bytes:
                            continue
                        try:
                            with zf.open(info, "r") as mfh:
                                head = mfh.read(64)
                                is_pkl_member = (
                                    low.endswith((".pkl", ".pickle"))
                                    or (len(head) >= 2 and head[0] == 0x80 and head[1] in (2, 3, 4, 5))
                                    or (head.startswith(b"c") and b"\n" in head)
                                )
                                if not is_pkl_member:
                                    continue
                                rest = mfh.read(self.max_pickle_bytes - len(head))
                                findings.extend(
                                    inspect_pickle_bytes(head + rest, file_path=str(path), member_path=info.filename)
                                )
                        except RuntimeError:
                            # Encrypted or corrupt member already flagged by HardenedArchiveInspector
                            continue
            except Exception:
                return findings
            return findings

        return []
