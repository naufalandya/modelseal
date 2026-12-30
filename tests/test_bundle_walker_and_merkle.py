from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from modelseal import (
    BundleKind,
    BundleWalkConfig,
    ModelBundleWalker,
    ModelFormat,
    Severity,
    StreamingMerkleHasher,
)
from modelseal.interfaces.cli import main as cli_main


def _write_st(path: Path, payload: bytes = b"\x00" * 32) -> None:
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [8], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)


def test_sharded_llm_bundle_topology_detects_missing_orphan_and_traversal_shards(tmp_path: Path) -> None:
    bundle = tmp_path / "llama_70b_sharded"
    bundle.mkdir()
    (bundle / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
    (bundle / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer"}))
    _write_st(bundle / "model-00001-of-00002.safetensors")
    _write_st(bundle / "shadow_unindexed.safetensors")  # orphan weight file!
    (bundle / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 140000000000},
                "weight_map": {
                    "layers.0.weight": "model-00001-of-00002.safetensors",
                    "layers.1.weight": "model-00002-of-00002.safetensors",  # missing!
                    "layers.evil": "../../outside.safetensors",  # traversal!
                },
            }
        )
    )

    walker = ModelBundleWalker()
    inv = walker.walk(bundle)
    assert inv.bundle_kind == BundleKind.SHARDED_LLM_BUNDLE
    assert len(inv.shard_topologies) == 1
    topo = inv.shard_topologies[0]
    assert topo.missing_shards == ("model-00002-of-00002.safetensors",)
    assert topo.orphan_weight_files == ("shadow_unindexed.safetensors",)
    rule_ids = {f.rule_id for f in inv.findings}
    assert {"MS-BND-001", "MS-BND-002", "MS-BND-003"} <= rule_ids
    assert inv.max_severity == Severity.CRITICAL
    assert inv.bundle_merkle_root is not None and len(inv.bundle_merkle_root) == 64


def test_lora_bundle_classification_and_merkle_tamper_sensitivity(tmp_path: Path) -> None:
    lora = tmp_path / "lora_id"
    lora.mkdir()
    (lora / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}))
    _write_st(lora / "adapter_model.safetensors", b"\x01" * 64)

    walker = ModelBundleWalker(hasher=StreamingMerkleHasher(chunk_size=4096))
    inv1 = walker.walk(lora)
    assert inv1.bundle_kind == BundleKind.LORA_ADAPTER_BUNDLE
    assert inv1.findings == ()

    # Re-walk is 100% deterministic
    inv2 = walker.walk(lora)
    assert inv1.bundle_merkle_root == inv2.bundle_merkle_root

    # Flip 1 single byte in adapter weights -> bundle Merkle root MUST change!
    raw = bytearray((lora / "adapter_model.safetensors").read_bytes())
    raw[-1] ^= 0xFF
    (lora / "adapter_model.safetensors").write_bytes(bytes(raw))
    inv3 = walker.walk(lora)
    assert inv3.bundle_merkle_root != inv1.bundle_merkle_root


def test_streaming_merkle_hasher_handles_multichunk_files_deterministically(tmp_path: Path) -> None:
    big = tmp_path / "shard.safetensors"
    # Write ~100 KiB across 25 chunks of 4 KiB
    data = bytes((i % 251) for i in range(100 * 1024))
    big.write_bytes(data)

    hasher = StreamingMerkleHasher(chunk_size=4096)
    d1 = hasher.hash_file(big)
    assert d1.size_bytes == len(data)
    assert d1.chunk_count == 25
    assert len(d1.sha256) == 64
    assert len(d1.merkle_root) == 64
    assert d1.sha256 != d1.merkle_root


def test_symlink_escape_outside_bundle_root_is_flagged_and_blocked(tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET_CREDENTIAL")
    bundle = tmp_path / "model_repo"
    bundle.mkdir()
    _write_st(bundle / "model.safetensors")

    link = bundle / "escape_link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privileges")

    inv = ModelBundleWalker().walk(bundle)
    assert any(f.rule_id == "MS-ARC-005" for f in inv.findings)
    assert all(a.relative_path != "escape_link.txt" for a in inv.artifacts)


def test_cli_inspect_json_and_fail_on_findings(tmp_path: Path, capsys) -> None:
    clean_file = tmp_path / "clean.safetensors"
    _write_st(clean_file)
    rc = cli_main(["inspect", str(clean_file), "--json", "--fail-on-findings"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["bundle_kind"] == "single_weight_file"
    assert out["artifacts"][0]["sniff"]["detected_format"] == ModelFormat.SAFETENSORS.value
    assert out["findings"] == []

    # Spoofed file triggers exit code 1 with --fail-on-findings
    spoof = tmp_path / "evil.safetensors"
    spoof.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00}\x94.")
    rc_bad = cli_main(["inspect", str(spoof), "--json", "--fail-on-findings"])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert any(f["rule_id"] == "MS-FMT-001" for f in out_bad["findings"])


def test_real_workspace_onnx_and_safetensors_zero_false_positives() -> None:
    """Validate zero false positives on real trained ONNX & SafeTensors artifacts if available locally."""
    real_dir = Path(__file__).resolve().parents[2] / "convodag" / "artifacts"
    if not real_dir.exists():
        pytest.skip("Sibling real model artifacts directory not present in CI environment")

    inv = ModelBundleWalker(config=BundleWalkConfig(compute_hashes=True)).walk(real_dir)
    by_name = {a.relative_path: a for a in inv.artifacts}
    assert by_name["slot_tagger.onnx"].sniff.detected_format == ModelFormat.ONNX
    assert by_name["query_proj.onnx"].sniff.detected_format == ModelFormat.ONNX
    assert by_name["dynamic_weights.safetensors"].sniff.detected_format == ModelFormat.SAFETENSORS
    assert by_name["slot_tagger.safetensors"].sniff.detected_format == ModelFormat.SAFETENSORS
    assert inv.findings == ()
    assert inv.walk_latency_ms < 500.0
