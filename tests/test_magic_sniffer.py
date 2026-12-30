from __future__ import annotations

import bz2
import gzip
import io
import json
import lzma
import pickle
import struct
import tarfile
import zipfile
from pathlib import Path

from modelseal import MagicByteSniffer, ModelFormat, Severity


def _make_safetensors_bytes(tensor_bytes: bytes = b"\x00" * 16) -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(tensor_bytes)]}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + tensor_bytes


def _make_gguf_bytes(version: int = 3) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", version, 0, 0)


def _make_onnx_proto_bytes() -> bytes:
    # Field 1 (ir_version=9, varint), Field 2 (producer_name="pytorch"), Field 7 (graph, empty msg)
    producer = b"pytorch"
    return bytes([0x08, 0x09, 0x12, len(producer)]) + producer + bytes([0x3A, 0x00])


def _make_tf_savedmodel_bytes() -> bytes:
    # Field 1 (saved_model_schema_version=1), Field 2 (meta_graphs = nested protobuf bytes)
    nested = bytes([0x0A, 0x04]) + b"serv"
    return bytes([0x08, 0x01, 0x12, len(nested)]) + nested


def _make_npy_bytes() -> bytes:
    hdr = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }  \n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + b"\x00" * 8


def test_magic_sniffer_identifies_all_core_formats_accurately(tmp_path: Path) -> None:
    sniffer = MagicByteSniffer()

    # 1. SafeTensors
    f_st = tmp_path / "model.safetensors"
    f_st.write_bytes(_make_safetensors_bytes())
    res, findings = sniffer.sniff(f_st)
    assert res.detected_format == ModelFormat.SAFETENSORS
    assert not res.extension_mismatch and findings == []

    # 2. GGUF v3
    f_gguf = tmp_path / "llama3.gguf"
    f_gguf.write_bytes(_make_gguf_bytes(3))
    res, findings = sniffer.sniff(f_gguf)
    assert res.detected_format == ModelFormat.GGUF and "gguf_v3" in res.notes
    assert findings == []

    # 3. ONNX protobuf (zero onnx dependency!)
    f_onnx = tmp_path / "encoder.onnx"
    f_onnx.write_bytes(_make_onnx_proto_bytes())
    res, findings = sniffer.sniff(f_onnx)
    assert res.detected_format == ModelFormat.ONNX and findings == []

    # 4. TensorFlow SavedModel .pb
    f_pb = tmp_path / "saved_model.pb"
    f_pb.write_bytes(_make_tf_savedmodel_bytes())
    res, findings = sniffer.sniff(f_pb)
    assert res.detected_format == ModelFormat.TENSORFLOW_SAVEDMODEL and findings == []

    # 5. TFLite FlatBuffer
    f_tfl = tmp_path / "edge.tflite"
    f_tfl.write_bytes(b"\x1c\x00\x00\x00TFL3" + b"\x00" * 32)
    res, findings = sniffer.sniff(f_tfl)
    assert res.detected_format == ModelFormat.TFLITE and findings == []

    # 6. HDF5 Keras
    f_h5 = tmp_path / "legacy.h5"
    f_h5.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 32)
    res, findings = sniffer.sniff(f_h5)
    assert res.detected_format == ModelFormat.HDF5_KERAS and findings == []

    # 7. Keras 3 ZIP (.keras)
    f_keras = tmp_path / "model.keras"
    with zipfile.ZipFile(f_keras, "w") as zf:
        zf.writestr("config.json", '{"class_name": "Sequential"}')
        zf.writestr("metadata.json", '{"keras_version": "3.0.0"}')
        zf.writestr("model.weights.h5", b"\x89HDF\r\n\x1a\n")
    res, findings = sniffer.sniff(f_keras)
    assert res.detected_format == ModelFormat.KERAS_ZIP and findings == []

    # 8. PyTorch ZIP (.pt)
    f_pt = tmp_path / "weights.pt"
    with zipfile.ZipFile(f_pt, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"a": 1}, protocol=2))
        zf.writestr("archive/version", "3\n")
    res, findings = sniffer.sniff(f_pt)
    assert res.detected_format == ModelFormat.PYTORCH_ZIP and findings == []

    # 9. Skops ZIP (.skops)
    f_skops = tmp_path / "clf.skops"
    with zipfile.ZipFile(f_skops, "w") as zf:
        zf.writestr("schema.json", '{"__class__": "LogisticRegression"}')
        zf.writestr("coef.npy", _make_npy_bytes())
    res, findings = sniffer.sniff(f_skops)
    assert res.detected_format == ModelFormat.SKOPS_ZIP and findings == []

    # 10. NumPy .npy & .npz
    f_npy = tmp_path / "arr.npy"
    f_npy.write_bytes(_make_npy_bytes())
    res, _ = sniffer.sniff(f_npy)
    assert res.detected_format == ModelFormat.NUMPY_NPY

    f_npz = tmp_path / "bundle.npz"
    with zipfile.ZipFile(f_npz, "w") as zf:
        zf.writestr("arr_0.npy", _make_npy_bytes())
    res, _ = sniffer.sniff(f_npz)
    assert res.detected_format == ModelFormat.NUMPY_NPZ

    # 11. Raw Pickle protocol 4 & protocol 0
    f_pkl4 = tmp_path / "raw.pkl"
    f_pkl4.write_bytes(pickle.dumps({"k": [1, 2, 3]}, protocol=4))
    res, _ = sniffer.sniff(f_pkl4)
    assert res.detected_format == ModelFormat.PICKLE_RAW

    f_pkl0 = tmp_path / "legacy.pickle"
    f_pkl0.write_bytes(b"cos\nsystem\n(S'id'\ntR.")
    res, _ = sniffer.sniff(f_pkl0)
    assert res.detected_format == ModelFormat.PICKLE_RAW

    # 12. Compressed Joblib (gzip, bz2, xz) peeking inner PICKLE_RAW!
    for ext_c, comp_fn, cname in ((".joblib", gzip.compress, "gzip"), (".joblib", bz2.compress, "bz2"), (".joblib", lzma.compress, "xz")):
        f_jb = tmp_path / f"sklearn_{cname}{ext_c}"
        f_jb.write_bytes(comp_fn(pickle.dumps({"model": "rf"}, protocol=4)))
        res, findings = sniffer.sniff(f_jb)
        assert res.detected_format == ModelFormat.JOBLIB_COMPRESSED
        assert res.compression == cname
        assert res.inner_format == ModelFormat.PICKLE_RAW
        assert findings == []

    # 13. TAR & TAR.GZ
    f_tar = tmp_path / "legacy.tar"
    with tarfile.open(f_tar, "w") as tf:
        info = tarfile.TarInfo("weights.bin")
        payload = b"hello"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    res, _ = sniffer.sniff(f_tar)
    assert res.detected_format == ModelFormat.ARCHIVE_TAR

    # 14. HF JSON configs, LoRA adapter, Shard Index, Jinja template, Python modeling script
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    assert sniffer.sniff(tmp_path / "config.json")[0].detected_format == ModelFormat.HF_CONFIG_JSON

    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    assert sniffer.sniff(tmp_path / "tokenizer_config.json")[0].detected_format == ModelFormat.HF_TOKENIZER_CONFIG

    (tmp_path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}))
    assert sniffer.sniff(tmp_path / "adapter_config.json")[0].detected_format == ModelFormat.LORA_ADAPTER_CONFIG

    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-00001.safetensors"}}))
    assert sniffer.sniff(tmp_path / "model.safetensors.index.json")[0].detected_format == ModelFormat.SAFETENSORS_SHARD_INDEX

    (tmp_path / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}")
    assert sniffer.sniff(tmp_path / "chat_template.jinja")[0].detected_format == ModelFormat.JINJA_TEMPLATE

    (tmp_path / "modeling_custom.py").write_text("import torch\nclass CustomModel: pass\n")
    assert sniffer.sniff(tmp_path / "modeling_custom.py")[0].detected_format == ModelFormat.PYTHON_SOURCE


def test_detects_extension_spoofing_polyglots_and_7z_smuggling(tmp_path: Path) -> None:
    sniffer = MagicByteSniffer()

    # Attack 1: Malicious pickle disguised as `.safetensors` (CVE-2025-1889)
    spoof_st = tmp_path / "innocent.safetensors"
    spoof_st.write_bytes(pickle.dumps({"evil": 1}, protocol=4))
    res, findings = sniffer.sniff(spoof_st)
    assert res.detected_format == ModelFormat.PICKLE_RAW
    assert res.extension_mismatch is True
    assert any(f.rule_id == "MS-FMT-001" and f.severity == Severity.CRITICAL for f in findings)

    # Attack 2: PyTorch ZIP disguised as `.onnx`
    spoof_onnx = tmp_path / "model.onnx"
    with zipfile.ZipFile(spoof_onnx, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"pwn": 1}, protocol=2))
    res, findings = sniffer.sniff(spoof_onnx)
    assert res.detected_format == ModelFormat.PYTORCH_ZIP
    assert res.extension_mismatch is True
    assert any(f.rule_id == "MS-FMT-001" and f.severity == Severity.CRITICAL for f in findings)

    # Attack 3: SafeTensors + trailing ZIP polyglot (valid SafeTensors header, valid ZIP EOCD at tail!)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", b"cos\nsystem\n(S'id'\ntR.")
    poly = tmp_path / "polyglot.safetensors"
    poly.write_bytes(_make_safetensors_bytes(b"\x00" * 32) + buf.getvalue())
    res, findings = sniffer.sniff(poly)
    assert res.detected_format == ModelFormat.SAFETENSORS
    assert res.is_polyglot is True
    assert "trailing_zip_eocd" in res.polyglot_indicators
    assert any(f.rule_id == "MS-FMT-002" and f.severity == Severity.CRITICAL for f in findings)

    # Attack 4: 7-Zip archive smuggling (CVE-2025-1889)
    f_7z = tmp_path / "weights.pt"
    f_7z.write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\x00" * 26)
    res, findings = sniffer.sniff(f_7z)
    assert res.detected_format == ModelFormat.ARCHIVE_7Z
    rule_ids = {f.rule_id for f in findings}
    assert "MS-ARC-008" in rule_ids
    assert "MS-FMT-001" in rule_ids
