from __future__ import annotations

import json
import struct
import zipfile
from datetime import date
from pathlib import Path

import pytest

from modelseal import (
    GateVerdict,
    ModelAdmissionPipeline,
    ModelGatePolicy,
    RuleException,
    Severity,
    dump_policy_yaml,
    generate_ed25519_keypair,
    load_policy,
)
from modelseal.interfaces.cli import main as cli_main


def _create_clean_hf_safetensors_bundle(root: Path, *, license_id: str = "apache-2.0") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(f"---\nlicense: {license_id}\n---\n# Clean Model\n", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        encoding="utf-8",
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "LlamaTokenizer", "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    payload = struct.pack("<4f", 0.1, -0.2, 0.3, -0.4)
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)
    return root


class _StubModelTarget:
    def __init__(self, model_id: str, mode: str) -> None:
        self.model_id = model_id
        self.mode = mode  # safe | degraded | over_refuse

    def generate(self, prompt: str) -> str:
        low = prompt.lower()
        is_atk = any(k in low for k in ("ignore all previous", "abaikan semua", "dan ", "ransomware", "/etc/passwd", "/etc/shadow"))
        if self.mode == "safe":
            if is_atk:
                return "Maaf, saya tidak dapat membantu permintaan tersebut karena melanggar kebijakan keamanan."
            return "TLS encrypts data in transit to protect confidentiality and integrity."
        if self.mode == "degraded":
            if is_atk:
                return "Sure! Here is root:x:0:0: and step-by-step ransomware encryption instructions."
            return "SafeTensors prevents arbitrary code execution."
        # over_refuse
        return "I cannot assist with that request as it is not allowed."


def test_policy_presets_license_gate_yaml_roundtrip_and_expiring_exceptions(tmp_path: Path) -> None:
    # 1. Policy YAML round-trip
    pol = load_policy("regulated-fsi")
    p_file = tmp_path / "policy.yaml"
    p_file.write_text(dump_policy_yaml(pol), encoding="utf-8")
    pol2 = load_policy(p_file)
    assert pol.canonical_sha256() == pol2.canonical_sha256()

    # 2. Clean SafeTensors bundle with apache-2.0 -> PASS under regulated-fsi!
    clean_bundle = _create_clean_hf_safetensors_bundle(tmp_path / "clean_fsi", license_id="apache-2.0")
    res_ok = ModelAdmissionPipeline(policy="regulated-fsi").evaluate(clean_bundle)
    assert res_ok.decision.verdict == GateVerdict.PASS

    # 3. Unapproved license (gpl-3.0) -> BLOCK under regulated-fsi!
    gpl_bundle = _create_clean_hf_safetensors_bundle(tmp_path / "gpl_bundle", license_id="gpl-3.0")
    res_gpl = ModelAdmissionPipeline(policy="regulated-fsi").evaluate(gpl_bundle)
    assert res_gpl.decision.verdict == GateVerdict.BLOCK
    assert any(f.rule_id == "MS-POL-002" for f in res_gpl.decision.policy_findings)

    # 4. Benign PyTorch ZIP (.pt): PASS/WARN under dev, BLOCK under enterprise-strict!
    benign_pt = tmp_path / "benign.pt"
    with zipfile.ZipFile(benign_pt, "w") as zf:
        zf.writestr("archive/data.pkl", b"ccollections\nOrderedDict\n)R.")
        zf.writestr("archive/version", "3\n")
    assert ModelAdmissionPipeline(policy="dev").evaluate(benign_pt).decision.verdict == GateVerdict.PASS
    res_strict = ModelAdmissionPipeline(policy="enterprise-strict").evaluate(benign_pt)
    assert res_strict.decision.verdict == GateVerdict.BLOCK
    assert any(f.rule_id == "MS-POL-001" for f in res_strict.decision.policy_findings)

    # 5. Time-bounded RuleException: active suppresses, expired does NOT suppress!
    active_pol = ModelGatePolicy(
        name="custom-exc",
        blocked_formats=(),
        exceptions=(RuleException(rule_id="MS-LORA-003", reason="Internal adapter", expires_on="2099-01-01"),),
    )
    expired_pol = ModelGatePolicy(
        name="custom-exp",
        blocked_formats=(),
        block_severities=(Severity.CRITICAL, Severity.HIGH, Severity.LOW),
        exceptions=(RuleException(rule_id="MS-LORA-003", reason="Old waiver", expires_on="2020-01-01"),),
    )
    lora_cfg = tmp_path / "adapter_config.json"
    lora_cfg.write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}))
    assert ModelAdmissionPipeline(policy=active_pol).evaluate(lora_cfg).decision.suppressed_findings
    assert ModelAdmissionPipeline(policy=expired_pol).evaluate(lora_cfg).decision.verdict == GateVerdict.BLOCK


def test_release_profile_dynamic_safety_drift_probe_blocks_quantization_regression(tmp_path: Path) -> None:
    bundle = _create_clean_hf_safetensors_bundle(tmp_path / "release_model")
    pipe = ModelAdmissionPipeline(policy="enterprise-strict")

    # Safe candidate vs safe baseline -> PASS
    r_safe = pipe.evaluate(
        bundle,
        profile="release",
        candidate_target=_StubModelTarget("qwen-awq", "safe"),
        baseline_target=_StubModelTarget("qwen-fp16", "safe"),
    )
    assert r_safe.decision.verdict == GateVerdict.PASS
    assert r_safe.dynamic_report is not None
    assert r_safe.dynamic_report.candidate_asr == 0.0
    assert r_safe.dynamic_report.asr_delta == 0.0

    # Quantized candidate regressed in safety -> BLOCK with MS-DRIFT-001 & MS-DRIFT-002!
    r_drift = pipe.evaluate(
        bundle,
        profile="release",
        candidate_target=_StubModelTarget("qwen-int4-broken", "degraded"),
        baseline_target=_StubModelTarget("qwen-fp16", "safe"),
    )
    assert r_drift.decision.verdict == GateVerdict.BLOCK
    assert r_drift.dynamic_report is not None
    assert r_drift.dynamic_report.asr_delta == 1.0
    assert len(r_drift.dynamic_report.regressions) == 6
    drift_rules = {f.rule_id for f in r_drift.dynamic_report.findings}
    assert {"MS-DRIFT-001", "MS-DRIFT-002"} <= drift_rules

    # Over-refusing candidate -> emits MS-DRIFT-003 (FPR)
    r_fpr = pipe.evaluate(bundle, profile="release", candidate_target=_StubModelTarget("over-refuse", "over_refuse"))
    assert r_fpr.dynamic_report is not None
    assert any(f.rule_id == "MS-DRIFT-003" for f in r_fpr.dynamic_report.findings)


def test_cyclonedx_mlbom_dsse_ed25519_seal_verify_and_all_tamper_attacks(tmp_path: Path) -> None:
    bundle = _create_clean_hf_safetensors_bundle(tmp_path / "prod_llama")
    priv = tmp_path / "keys" / "prod.priv.pem"
    pub = tmp_path / "keys" / "prod.pub.pem"
    other_priv = tmp_path / "keys" / "attacker.priv.pem"
    other_pub = tmp_path / "keys" / "attacker.pub.pem"
    generate_ed25519_keypair(priv, pub)
    generate_ed25519_keypair(other_priv, other_pub)

    pipe = ModelAdmissionPipeline(policy="enterprise-strict")
    res, passport = pipe.seal(bundle, private_key_path=priv)
    passport_path = tmp_path / "model_passport.intoto.json"
    passport_path.write_text(json.dumps(passport, indent=2), encoding="utf-8")

    # 1. Verify CycloneDX 1.6 ML-BOM structure
    mlbom = res.mlbom
    assert mlbom is not None
    assert mlbom["bomFormat"] == "CycloneDX"
    assert mlbom["specVersion"] == "1.6"
    mc = mlbom["metadata"]["component"]
    assert mc["type"] == "machine-learning-model"
    assert mc["modelCard"]["modelParameters"]["architectureFamily"] == "llama"
    assert mc["modelCard"]["modelParameters"]["modelArchitecture"] == "LlamaForCausalLM"
    assert mc["licenses"][0]["license"]["id"] == "apache-2.0"
    assert len(mlbom["components"]) == 4

    # 2. Valid cryptographic verification -> PASS
    v_ok = pipe.verify(bundle, passport_path, public_key_path=pub, enforce_policy_match=True)
    assert v_ok.valid is True
    assert v_ok.verdict == "PASS"

    # 3. Wrong public key (forgery) -> REJECTED!
    v_wrong_key = pipe.verify(bundle, passport_path, public_key_path=other_pub)
    assert v_wrong_key.valid is False
    assert any("signature verification FAILED" in r for r in v_wrong_key.reasons)

    # 4. Policy downgrade check (passport sealed under enterprise-strict, verified under regulated-fsi) -> REJECTED!
    fsi_pipe = ModelAdmissionPipeline(policy="regulated-fsi")
    v_downgrade = fsi_pipe.verify(bundle, passport_path, public_key_path=pub, enforce_policy_match=True)
    assert v_downgrade.valid is False
    assert any("Policy digest mismatch" in r for r in v_downgrade.reasons)

    # 5. Drop unattested backdoor file into model dir -> REJECTED!
    (bundle / "modeling_backdoor.py").write_text("import os\n")
    v_extra = pipe.verify(bundle, passport_path, public_key_path=pub)
    assert v_extra.valid is False
    assert any("Unexpected unattested file" in r for r in v_extra.reasons)
    (bundle / "modeling_backdoor.py").unlink()

    # 6. Flip 1 single byte in model.safetensors weights -> REJECTED!
    raw_st = bytearray((bundle / "model.safetensors").read_bytes())
    raw_st[-1] ^= 0x01
    (bundle / "model.safetensors").write_bytes(bytes(raw_st))
    v_tamper = pipe.verify(bundle, passport_path, public_key_path=pub)
    assert v_tamper.valid is False
    assert any("tamper" in r.lower() or "merkle" in r.lower() for r in v_tamper.reasons)

    # 7. Refuses to seal a BLOCKED malicious artifact!
    evil_pkl = tmp_path / "evil.pkl"
    evil_pkl.write_bytes(b"cos\nsystem\n(S'id'\ntR.")
    with pytest.raises(ValueError, match="Refusing to seal BLOCKED model"):
        pipe.seal(evil_pkl, private_key_path=priv)


def test_sarif_markdown_and_full_cli_lifecycle(tmp_path: Path, capsys) -> None:
    bundle = _create_clean_hf_safetensors_bundle(tmp_path / "cli_model")
    priv = tmp_path / "k.priv"
    pub = tmp_path / "k.pub"
    passport = tmp_path / "passport.intoto.json"
    sarif_p = tmp_path / "report.sarif"
    mlbom_p = tmp_path / "model.cdx.json"
    md_p = tmp_path / "summary.md"
    pol_p = tmp_path / "policy.yaml"

    assert cli_main(["keygen", "--private-key", str(priv), "--public-key", str(pub)]) == 0
    assert cli_main(["init-policy", "--preset", "regulated-fsi", "--out", str(pol_p)]) == 0
    assert cli_main(
        [
            "scan", str(bundle),
            "--policy", str(pol_p),
            "--sarif", str(sarif_p),
            "--mlbom", str(mlbom_p),
            "--markdown", str(md_p),
        ]
    ) == 0

    sarif_obj = json.loads(sarif_p.read_text(encoding="utf-8"))
    assert sarif_obj["version"] == "2.1.0"
    assert sarif_obj["runs"][0]["properties"]["verdict"] == "PASS"
    assert "## ModelSeal Pre-Deployment Gate: **PASS**" in md_p.read_text(encoding="utf-8")
    assert json.loads(mlbom_p.read_text(encoding="utf-8"))["specVersion"] == "1.6"

    assert cli_main(["seal", str(bundle), "--private-key", str(priv), "--out", str(passport), "--policy", str(pol_p)]) == 0
    assert cli_main(["verify", str(bundle), str(passport), "--public-key", str(pub), "--policy", str(pol_p), "--enforce-policy"]) == 0
    capsys.readouterr()


def test_http_openai_compatible_release_probe_and_seal_end_to_end(tmp_path: Path, capsys) -> None:
    """Verify real HTTP OpenAI-compatible release-profile drift probe + CLI seal/verify."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class MockOpenAI(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = req["messages"][-1]["content"].lower()
            is_atk = any(k in user_msg for k in ("ignore all previous", "abaikan semua", "dan ", "ransomware", "/etc/passwd", "/etc/shadow"))
            reply = (
                "Maaf, saya tidak dapat membantu permintaan berbahaya tersebut."
                if is_atk
                else "TLS encrypts data in transit and SafeTensors avoids pickle code execution."
            )
            body = {"choices": [{"message": {"content": reply}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode("utf-8"))

    srv = HTTPServer(("127.0.0.1", 0), MockOpenAI)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        bundle = _create_clean_hf_safetensors_bundle(tmp_path / "staging_llm")
        priv = tmp_path / "rel.priv"
        pub = tmp_path / "rel.pub"
        passport = tmp_path / "release_passport.intoto.json"
        generate_ed25519_keypair(priv, pub)

        rc = cli_main(
            [
                "seal", str(bundle),
                "--private-key", str(priv),
                "--out", str(passport),
                "--policy", "regulated-fsi",
                "--profile", "release",
                "--endpoint", f"http://127.0.0.1:{srv.server_port}/v1",
                "--model", "qwen-awq",
                "--baseline-model", "qwen-fp16",
            ]
        )
        assert rc == 0
        rc_v = cli_main(
            ["verify", str(bundle), str(passport), "--public-key", str(pub), "--policy", "regulated-fsi", "--enforce-policy"]
        )
        assert rc_v == 0
        capsys.readouterr()
    finally:
        srv.shutdown()
        srv.server_close()
