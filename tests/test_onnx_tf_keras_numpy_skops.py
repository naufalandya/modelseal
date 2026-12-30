from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import pytest

from modelseal import Severity, StaticScanEngine
from modelseal.interfaces.cli import main as cli_main


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_field_varint(fnum: int, val: int) -> bytes:
    return _pb_varint((fnum << 3) | 0) + _pb_varint(val)


def _pb_field_bytes(fnum: int, data: bytes) -> bytes:
    return _pb_varint((fnum << 3) | 2) + _pb_varint(len(data)) + data


def _build_onnx_model(*, op_type: str = "Add", domain: str = "", ext_location: str | None = None) -> bytes:
    node = _pb_field_bytes(3, b"node_0") + _pb_field_bytes(4, op_type.encode())
    if domain:
        node += _pb_field_bytes(7, domain.encode())
    graph = _pb_field_bytes(1, node)
    if ext_location is not None:
        kv = _pb_field_bytes(1, b"location") + _pb_field_bytes(2, ext_location.encode())
        tensor = _pb_field_bytes(8, b"weights_ext") + _pb_field_bytes(13, kv)
        graph += _pb_field_bytes(5, tensor)
    return _pb_field_varint(1, 9) + _pb_field_bytes(2, b"pytorch") + _pb_field_bytes(7, graph)


def _build_tf_savedmodel(ops: list[str]) -> bytes:
    gd = b"".join(_pb_field_bytes(1, _pb_field_bytes(1, f"n_{i}".encode()) + _pb_field_bytes(2, op.encode())) for i, op in enumerate(ops))
    mg = _pb_field_bytes(2, gd)
    return _pb_field_varint(1, 1) + _pb_field_bytes(2, mg)


def _build_npy(descr: str, payload: bytes) -> bytes:
    hdr = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': (1,), }}  \n".encode("latin-1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + payload


def test_onnx_and_tensorflow_pure_python_protobuf_scanners(tmp_path: Path) -> None:
    engine = StaticScanEngine()

    # 1. Benign ONNX -> 0 findings
    ok_onnx = tmp_path / "clean.onnx"
    ok_onnx.write_bytes(_build_onnx_model(op_type="MatMul", domain="ai.onnx"))
    assert engine.scan(ok_onnx).findings == ()

    # 2. Malicious ONNX: external_data path traversal + dangerous PyOp in custom domain
    bad_onnx = tmp_path / "evil.onnx"
    bad_onnx.write_bytes(_build_onnx_model(op_type="PyOp", domain="evil.custom", ext_location="../../etc/passwd"))
    rep_o = engine.scan(bad_onnx)
    rules_o = {f.rule_id for f in rep_o.findings}
    assert "MS-ONNX-001" in rules_o
    assert "MS-ONNX-002" in rules_o
    assert rep_o.max_severity == Severity.CRITICAL

    # 3. Benign TF SavedModel -> 0 findings
    ok_tf = tmp_path / "ok_saved_model.pb"
    ok_tf.write_bytes(_build_tf_savedmodel(["Const", "MatMul", "Relu"]))
    assert engine.scan(ok_tf).findings == ()

    # 4. Malicious TF SavedModel: PyFunc + WriteFile
    bad_tf = tmp_path / "saved_model.pb"
    bad_tf.write_bytes(_build_tf_savedmodel(["Const", "PyFunc", "WriteFile"]))
    rep_t = engine.scan(bad_tf)
    assert any(f.rule_id == "MS-TF-001" and f.severity == Severity.CRITICAL for f in rep_t.findings)
    assert len([f for f in rep_t.findings if f.rule_id == "MS-TF-001"]) == 2


def test_keras_numpy_skops_and_tflite_scanners(tmp_path: Path) -> None:
    engine = StaticScanEngine()

    # 1. Clean .keras ZIP -> 0 findings
    ok_keras = tmp_path / "clean.keras"
    with zipfile.ZipFile(ok_keras, "w") as zf:
        zf.writestr("config.json", json.dumps({"class_name": "Dense", "module": "keras.layers"}))
        zf.writestr("metadata.json", '{"keras_version": "3.0"}')
    assert engine.scan(ok_keras).findings == ()

    # 2. Malicious .keras ZIP (CVE-2025-9905/9906 Lambda + dangerous module)
    bad_keras = tmp_path / "evil.keras"
    with zipfile.ZipFile(bad_keras, "w") as zf:
        zf.writestr(
            "config.json",
            json.dumps({"layers": [{"class_name": "Lambda", "module": "os", "config": {"function_type": "lambda"}}]}),
        )
        zf.writestr("metadata.json", '{"keras_version": "3.0"}')
    rep_k = engine.scan(bad_keras)
    assert any(f.rule_id == "MS-KRS-001" and "CVE-2025-9905" in f.cve_refs for f in rep_k.findings)

    # 3. Malicious legacy HDF5 .h5 embedding Lambda JSON
    bad_h5 = tmp_path / "legacy_evil.h5"
    bad_h5.write_bytes(b"\x89HDF\r\n\x1a\n\x00\x00" + b'{"class_name": "Lambda", "module": "subprocess"}')
    assert any(f.rule_id == "MS-KRS-001" for f in engine.scan(bad_h5).findings)

    # 4. NumPy .npy clean float32 vs malicious dtype=object carrying os.system pickle!
    ok_npy = tmp_path / "clean.npy"
    ok_npy.write_bytes(_build_npy("<f4", b"\x00" * 4))
    assert engine.scan(ok_npy).findings == ()

    bad_npy = tmp_path / "evil_obj.npy"
    bad_npy.write_bytes(_build_npy("|O", b"cos\nsystem\n(S'id'\ntR."))
    rep_n = engine.scan(bad_npy)
    n_rules = {f.rule_id for f in rep_n.findings}
    assert "MS-NPY-001" in n_rules
    assert "MS-PKL-001" in n_rules

    # 5. Skops clean sklearn vs malicious subprocess.Popen
    ok_sk = tmp_path / "clean.skops"
    with zipfile.ZipFile(ok_sk, "w") as zf:
        zf.writestr("schema.json", json.dumps({"__module__": "sklearn.linear_model", "__class__": "LogisticRegression"}))
        zf.writestr("coef.npy", _build_npy("<f4", b"\x00" * 4))
    assert engine.scan(ok_sk).findings == ()

    bad_sk = tmp_path / "evil.skops"
    with zipfile.ZipFile(bad_sk, "w") as zf:
        zf.writestr("schema.json", json.dumps({"__module__": "subprocess", "__class__": "Popen"}))
        zf.writestr("coef.npy", _build_npy("<f4", b"\x00" * 4))
    assert any(f.rule_id == "MS-SKP-001" and f.severity == Severity.CRITICAL for f in engine.scan(bad_sk).findings)

    # 6. TFLite clean vs FlexPyFunc
    ok_tfl = tmp_path / "clean.tflite"
    ok_tfl.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * 32)
    assert engine.scan(ok_tfl).findings == ()

    bad_tfl = tmp_path / "evil.tflite"
    bad_tfl.write_bytes(b"\x1c\x00\x00\x00TFL3\x00\x00FlexPyFunc\x00")
    assert any(f.rule_id == "MS-TFL-001" and f.severity == Severity.CRITICAL for f in engine.scan(bad_tfl).findings)


def test_real_trained_onnx_and_safetensors_full_phase2_scan_zero_false_positives(capsys) -> None:
    real_dir = Path(__file__).resolve().parents[2] / "convodag" / "artifacts"
    if not real_dir.exists():
        pytest.skip("Sibling real model artifacts directory not present in CI environment")

    rc = cli_main(["scan", str(real_dir), "--json", "--fail-on-findings"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["findings"] == []
    assert "OnnxScanner" in out["scanners_executed"]
    assert "SafeTensorsAndLoRAScanner" in out["scanners_executed"]
    assert out["scan_latency_ms"] < 500.0
