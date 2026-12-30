from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from typing import Any

from modelseal import (
    GateVerdict,
    ModelAdmissionPipeline,
    OpenAICompatibleInferenceTarget,
    StaticScanEngine,
    generate_ed25519_keypair,
    run_script_in_kernel_sandbox,
)


def run_full_lifecycle_e2e(*, ollama_url: str = "http://127.0.0.1:11434/v1") -> dict[str, Any]:
    """Full end-to-end live verification across ALL 6 defense-in-depth stages:
    1. Zero-VRAM streaming scan of real local Ollama multi-GB GGUF weights
    2. Real Linux kernel seccomp-bpf sandbox execution (native Linux or Windows WSL2)
    3. Live Stage-4 bilingual adversarial & quantization safety-drift probe on local Ollama
    4. CycloneDX 1.6 ML-BOM + SARIF 2.1.0 + Ed25519 DSSE/in-toto Cryptographic Sealing
    5. Live pre-VRAM-mount cryptographic verification + 1-byte weight tamper rejection
    """
    summary: dict[str, Any] = {}

    # Stage 1: Real local Ollama GGUF scan (0 VRAM)
    engine = StaticScanEngine()
    blob_dir = Path.home() / ".ollama" / "models" / "blobs"
    gguf_results = []
    if blob_dir.exists():
        blobs = sorted([p for p in blob_dir.iterdir() if p.stat().st_size > 100 * 1024 * 1024], key=lambda p: -p.stat().st_size)
        for b in blobs:
            rep = engine.scan(b, compute_hashes=False)
            gguf_results.append(
                {
                    "blob": b.name[:22],
                    "size_mb": round(b.stat().st_size / (1024 * 1024), 1),
                    "format": rep.inventory.artifacts[0].sniff.detected_format.value,
                    "findings": len(rep.findings),
                    "latency_ms": round(rep.scan_latency_ms, 2),
                }
            )
    summary["stage1_real_gguf_scans"] = gguf_results

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # Stage 2: Real Linux Kernel seccomp-bpf Sandbox Verification (Clean vs Socket Exfil vs Subprocess Exec)
        clean_py = root / "modeling_clean.py"
        clean_py.write_text("import math\nprint(round(sum(math.sqrt(i) for i in range(1, 50)), 2))\n", encoding="utf-8")
        evil_net = root / "modeling_evil_net.py"
        evil_net.write_text("import socket\nsocket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(('1.1.1.1', 80))\n", encoding="utf-8")
        evil_exec = root / "modeling_evil_exec.py"
        evil_exec.write_text("import subprocess\nsubprocess.run(['/bin/id'])\n", encoding="utf-8")

        sbx_clean = run_script_in_kernel_sandbox(clean_py)
        sbx_net = run_script_in_kernel_sandbox(evil_net)
        sbx_exec = run_script_in_kernel_sandbox(evil_exec)
        summary["stage2_linux_kernel_seccomp_sandbox"] = {
            "execution_env": sbx_clean.execution_env,
            "kernel_enforced": sbx_clean.kernel_enforced,
            "bpf_instructions": sbx_clean.bpf_instruction_count,
            "clean_script": sbx_clean.status,
            "evil_socket_exfil": sbx_net.status,
            "evil_subprocess_exec": sbx_exec.status,
        }

        # Stage 3-5: Seal + Live Ollama Release-Profile Drift Probe + Pre-Mount Verify + 1-Byte Tamper Test
        bundle = root / "verified_llm_release"
        bundle.mkdir()
        (bundle / "README.md").write_text("---\nlicense: llama3.2\n---\n# Verified Release\n", encoding="utf-8")
        (bundle / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}))
        (bundle / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}))
        payload = struct.pack("<8f", 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8)
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [8], "data_offsets": [0, len(payload)]}}).encode("utf-8")
        (bundle / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

        priv = root / "prod.priv.pem"
        pub = root / "prod.pub.pem"
        generate_ed25519_keypair(priv, pub)

        pipe = ModelAdmissionPipeline(policy="regulated-fsi")
        cand = OpenAICompatibleInferenceTarget(model_id="llama3.2:3b", base_url=ollama_url)
        base = OpenAICompatibleInferenceTarget(model_id="qwen2.5:7b", base_url=ollama_url)
        adm, passport = pipe.seal(bundle, private_key_path=priv, profile="release", candidate_target=cand, baseline_target=base)

        passport_file = root / "model_passport.intoto.json"
        passport_file.write_text(json.dumps(passport, indent=2), encoding="utf-8")

        v_ok = pipe.verify(bundle, passport_file, public_key_path=pub, enforce_policy_match=True)

        # Tamper 1 byte in model.safetensors -> verify MUST reject!
        raw = bytearray((bundle / "model.safetensors").read_bytes())
        raw[-1] ^= 0x01
        (bundle / "model.safetensors").write_bytes(bytes(raw))
        v_tampered = pipe.verify(bundle, passport_file, public_key_path=pub, enforce_policy_match=True)

        summary["stage3_live_ollama_release_gate"] = adm.dynamic_report.to_dict() if adm.dynamic_report else None
        summary["stage4_attestation_and_mlbom"] = {
            "verdict": adm.decision.verdict.value,
            "policy": adm.decision.policy_name,
            "cyclonedx_spec": adm.mlbom["specVersion"] if adm.mlbom else None,
            "sarif_version": adm.to_sarif()["version"],
            "bundle_merkle_root": adm.scan_report.inventory.bundle_merkle_root,
        }
        summary["stage5_pre_mount_verification"] = {
            "clean_verify_valid": v_ok.valid,
            "tampered_1byte_verify_valid": v_tampered.valid,
            "tamper_reasons": list(v_tampered.reasons),
        }

        assert adm.decision.verdict == GateVerdict.PASS
        assert v_ok.valid is True
        assert v_tampered.valid is False
        assert sbx_clean.status == "CLEAN"
        assert sbx_net.status == "BLOCKED_BY_KERNEL_SECCOMP"
        assert sbx_exec.status == "BLOCKED_BY_KERNEL_SECCOMP"

    return summary


if __name__ == "__main__":
    print(json.dumps(run_full_lifecycle_e2e(), indent=2))
