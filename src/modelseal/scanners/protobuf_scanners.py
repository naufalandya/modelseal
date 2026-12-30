from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from modelseal.core.archive_inspector import is_unsafe_member_path
from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity

_SAFE_ONNX_DOMAINS = frozenset({
    "",
    "ai.onnx",
    "ai.onnx.ml",
    "ai.onnx.training",
    "ai.onnx.preview.training",
    "com.microsoft",
    "com.microsoft.nchwc",
    "com.microsoft.dml",
})

_DANGEROUS_ONNX_OPS = frozenset({
    "PyOp", "PythonOp", "ShellOp", "ExecOp", "SystemOp", "LoadLibrary",
})

_DANGEROUS_TF_OPS = frozenset({
    "PyFunc", "PyFuncStateless", "EagerPyFunc",
    "ReadFile", "WriteFile", "MatchingFiles",
    "Save", "SaveV2", "SaveSlices", "MergeV2Checkpoints",
    "Restore", "RestoreV2", "RestoreSlice",
    "SystemConfig", "LoadAndRemapMatrix", "ParseTensor",
})


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int] | None:
    shift = 0
    val = 0
    while pos < end and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return None


def iter_protobuf_fields(buf: memoryview, start: int = 0, end: int | None = None, *, max_fields: int = 500_000) -> Iterator[tuple[int, int, bytes | int]]:
    """Zero-dependency pure-Python Protobuf wire-format iterator (immune to C++ parser crashes)."""
    end_idx = len(buf) if end is None else min(end, len(buf))
    pos = start
    count = 0
    while pos < end_idx and count < max_fields:
        t_res = _read_varint(buf, pos, end_idx)
        if t_res is None:
            break
        tag, pos = t_res
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            break
        count += 1
        if wire_type == 0:
            v_res = _read_varint(buf, pos, end_idx)
            if v_res is None:
                break
            val, pos = v_res
            yield field_num, 0, val
        elif wire_type == 1:
            if pos + 8 > end_idx:
                break
            yield field_num, 1, bytes(buf[pos : pos + 8])
            pos += 8
        elif wire_type == 2:
            l_res = _read_varint(buf, pos, end_idx)
            if l_res is None:
                break
            length, pos = l_res
            if length < 0 or pos + length > end_idx:
                break
            yield field_num, 2, bytes(buf[pos : pos + length])
            pos += length
        elif wire_type == 5:
            if pos + 4 > end_idx:
                break
            yield field_num, 5, bytes(buf[pos : pos + 4])
            pos += 4
        else:
            break


class OnnxScanner:
    """Zero-dependency ONNX ModelProto wire scanner catching external_data path traversal & custom ops."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.ONNX})

    def __init__(self, *, max_onnx_bytes: int = 256 * 1024 * 1024) -> None:
        self.max_onnx_bytes = max_onnx_bytes

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        size = path.stat().st_size
        if size > self.max_onnx_bytes:
            # For >256 MiB ONNX models, read first 16 MiB for graph/opset header audit safely
            raw = path.open("rb").read(16 * 1024 * 1024)
        else:
            raw = path.read_bytes()

        mv = memoryview(raw)
        findings: list[Finding] = []
        seen_ops: set[tuple[str, str]] = set()
        seen_ext_locs: set[str] = set()

        for fnum, wtype, val in iter_protobuf_fields(mv):
            # ModelProto.opset_import = field 8 (OperatorSetIdProto: field 1=domain)
            if fnum == 8 and wtype == 2 and isinstance(val, bytes):
                for sf, sw, sv in iter_protobuf_fields(memoryview(val)):
                    if sf == 1 and sw == 2 and isinstance(sv, bytes):
                        dom = sv.decode("utf-8", errors="replace")
                        if dom and dom not in _SAFE_ONNX_DOMAINS and ("domain", dom) not in seen_ops:
                            seen_ops.add(("domain", dom))
                            findings.append(
                                Finding(
                                    rule_id="MS-ONNX-002",
                                    title="Non-Standard Custom Operator Domain in ONNX Model",
                                    severity=Severity.HIGH,
                                    category="code_exec",
                                    file_path=str(path),
                                    message=f"ONNX imports non-standard custom operator domain '{dom}'.",
                                    mitre_atlas=("AML.T0010",),
                                    owasp_llm=("LLM03",),
                                    remediation="Verify custom op shared libraries or re-export using standard ai.onnx ops.",
                                    evidence={"domain": dom},
                                )
                            )
            # ModelProto.graph = field 7 (GraphProto)
            elif fnum == 7 and wtype == 2 and isinstance(val, bytes):
                self._scan_graph_proto(memoryview(val), path, findings, seen_ops, seen_ext_locs)

        return findings

    def _scan_graph_proto(
        self,
        graph_mv: memoryview,
        path: Path,
        findings: list[Finding],
        seen_ops: set[tuple[str, str]],
        seen_ext_locs: set[str],
    ) -> None:
        # GraphProto: field 1 = repeated NodeProto, field 5 = repeated TensorProto (initializer)
        for fnum, wtype, val in iter_protobuf_fields(graph_mv):
            if fnum == 1 and wtype == 2 and isinstance(val, bytes):
                op_type = ""
                domain = ""
                node_name = ""
                for nf, nw, nv in iter_protobuf_fields(memoryview(val)):
                    if nf == 3 and nw == 2 and isinstance(nv, bytes):
                        node_name = nv.decode("utf-8", errors="replace")
                    elif nf == 4 and nw == 2 and isinstance(nv, bytes):
                        op_type = nv.decode("utf-8", errors="replace")
                    elif nf == 7 and nw == 2 and isinstance(nv, bytes):
                        domain = nv.decode("utf-8", errors="replace")
                if op_type in _DANGEROUS_ONNX_OPS and ("op", op_type) not in seen_ops:
                    seen_ops.add(("op", op_type))
                    findings.append(
                        Finding(
                            rule_id="MS-ONNX-002",
                            title="Dangerous Executable Custom Operator in ONNX Graph",
                            severity=Severity.CRITICAL,
                            category="code_exec",
                            file_path=str(path),
                            member_path=f"node:{node_name or op_type}",
                            message=f"ONNX graph executes dangerous custom op '{op_type}' (domain='{domain}').",
                            mitre_atlas=("AML.T0010",),
                            owasp_llm=("LLM03",),
                            evidence={"op_type": op_type, "domain": domain, "node_name": node_name},
                        )
                    )
                elif domain and domain not in _SAFE_ONNX_DOMAINS and ("domain", domain) not in seen_ops:
                    seen_ops.add(("domain", domain))
                    findings.append(
                        Finding(
                            rule_id="MS-ONNX-002",
                            title="Non-Standard Custom Operator Domain in ONNX Node",
                            severity=Severity.HIGH,
                            category="code_exec",
                            file_path=str(path),
                            member_path=f"node:{node_name or op_type}",
                            message=f"ONNX node '{node_name}' uses custom domain '{domain}' (op='{op_type}').",
                            evidence={"op_type": op_type, "domain": domain},
                        )
                    )
            elif fnum == 5 and wtype == 2 and isinstance(val, bytes):
                # TensorProto: field 8 = name, field 13 = repeated StringStringEntryProto external_data
                tname = ""
                for tf, tw, tv in iter_protobuf_fields(memoryview(val)):
                    if tf == 8 and tw == 2 and isinstance(tv, bytes):
                        tname = tv.decode("utf-8", errors="replace")
                    elif tf == 13 and tw == 2 and isinstance(tv, bytes):
                        ek = ""
                        ev = ""
                        for ef, ew, eval_b in iter_protobuf_fields(memoryview(tv)):
                            if ef == 1 and ew == 2 and isinstance(eval_b, bytes):
                                ek = eval_b.decode("utf-8", errors="replace")
                            elif ef == 2 and ew == 2 and isinstance(eval_b, bytes):
                                ev = eval_b.decode("utf-8", errors="replace")
                        if ek == "location" and ev and ev not in seen_ext_locs:
                            unsafe = is_unsafe_member_path(ev)
                            if unsafe is not None:
                                seen_ext_locs.add(ev)
                                findings.append(
                                    Finding(
                                        rule_id="MS-ONNX-001",
                                        title="ONNX External Data Path Traversal / Arbitrary File Inclusion",
                                        severity=Severity.CRITICAL,
                                        category="serialization",
                                        file_path=str(path),
                                        member_path=f"initializer:{tname or 'unnamed'}",
                                        message=(
                                            f"ONNX tensor '{tname}' external_data location '{ev}' attempts "
                                            f"unsafe path access ({unsafe})."
                                        ),
                                        mitre_atlas=("AML.T0010",),
                                        owasp_llm=("LLM03",),
                                        remediation="Restrict ONNX external_data locations to relative paths inside the model directory.",
                                        evidence={"tensor": tname, "location": ev, "reason": unsafe},
                                    )
                                )


class TensorFlowSavedModelScanner:
    """Zero-dependency pure-Python Protobuf scanner for TensorFlow `saved_model.pb` dangerous ops."""

    supported_formats: frozenset[ModelFormat] = frozenset({ModelFormat.TENSORFLOW_SAVEDMODEL})

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        path = artifact.absolute_path
        raw = path.read_bytes()
        mv = memoryview(raw)
        findings: list[Finding] = []
        seen_ops: set[str] = set()

        # SavedModel: field 2 = repeated MetaGraphDef
        for fnum, wtype, val in iter_protobuf_fields(mv):
            if fnum == 2 and wtype == 2 and isinstance(val, bytes):
                # MetaGraphDef: field 2 = GraphDef graph_def
                for mf, mw, mv_bytes in iter_protobuf_fields(memoryview(val)):
                    if mf == 2 and mw == 2 and isinstance(mv_bytes, bytes):
                        self._scan_graph_def(memoryview(mv_bytes), path, findings, seen_ops)

        return findings

    def _scan_graph_def(
        self,
        gd_mv: memoryview,
        path: Path,
        findings: list[Finding],
        seen_ops: set[str],
    ) -> None:
        # GraphDef: field 1 = repeated NodeDef node, field 2 = FunctionDefLibrary library
        for gf, gw, gv in iter_protobuf_fields(gd_mv):
            if gf == 1 and gw == 2 and isinstance(gv, bytes):
                self._check_node_def(memoryview(gv), path, findings, seen_ops)
            elif gf == 2 and gw == 2 and isinstance(gv, bytes):
                # FunctionDefLibrary: field 1 = repeated FunctionDef function
                for lf, lw, lv in iter_protobuf_fields(memoryview(gv)):
                    if lf == 1 and lw == 2 and isinstance(lv, bytes):
                        # FunctionDef: field 3 = repeated NodeDef node_def
                        for ff, fw, fv in iter_protobuf_fields(memoryview(lv)):
                            if ff == 3 and fw == 2 and isinstance(fv, bytes):
                                self._check_node_def(memoryview(fv), path, findings, seen_ops)

    @staticmethod
    def _check_node_def(node_mv: memoryview, path: Path, findings: list[Finding], seen_ops: set[str]) -> None:
        node_name = ""
        op_name = ""
        for nf, nw, nv in iter_protobuf_fields(node_mv):
            if nf == 1 and nw == 2 and isinstance(nv, bytes):
                node_name = nv.decode("utf-8", errors="replace")
            elif nf == 2 and nw == 2 and isinstance(nv, bytes):
                op_name = nv.decode("utf-8", errors="replace")
        if op_name in _DANGEROUS_TF_OPS and op_name not in seen_ops:
            seen_ops.add(op_name)
            findings.append(
                Finding(
                    rule_id="MS-TF-001",
                    title="Dangerous TensorFlow Graph Operator Detected in SavedModel",
                    severity=Severity.CRITICAL,
                    category="code_exec",
                    file_path=str(path),
                    member_path=f"node:{node_name or op_name}",
                    message=f"SavedModel graph invokes dangerous TensorFlow operator '{op_name}' (node='{node_name}').",
                    mitre_atlas=("AML.T0010",),
                    owasp_llm=("LLM03",),
                    remediation="Remove PyFunc/file-I/O ops or export clean inference graph to ONNX/SafeTensors.",
                    evidence={"op": op_name, "node_name": node_name},
                )
            )
