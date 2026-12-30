# CLI & Library Reference

## CLI Commands Overview

| Command | Purpose | Exit Codes |
| :--- | :--- | :--- |
| `modelseal inspect <target>` | Phase 1 format sniffing, archive/shard forensics, and streaming Merkle hashing | `0` clean · `1` findings (with `--fail-on-findings`) · `2` missing path |
| `modelseal scan <target>` | Full static + policy (+ optional `--profile release` drift probe) gate + SARIF/ML-BOM/Markdown | `0` PASS/WARN · `1` BLOCK (or `--fail-on-findings`) · `2` missing path |
| `modelseal seal <target>` | Run gate and sign an Ed25519 DSSE / in-toto v1 Model Passport (refuses `BLOCK` models) | `0` sealed · `1` blocked or error |
| `modelseal verify <target> <passport>` | Cryptographically verify DSSE signature, policy digest, freshness, and live Merkle root on disk | `0` verified · `1` tampered / forged / expired / mismatch |
| `modelseal keygen` | Generate Ed25519 signing keypair (PKCS#8 private PEM + SPKI public PEM) | `0` created |
| `modelseal mlbom <target>` | Emit standalone CycloneDX 1.6 ML-BOM (`modelCard`) JSON | `0` emitted |
| `modelseal init-policy` | Export starter `policy.yaml` from `dev`, `enterprise-strict`, or `regulated-fsi` | `0` exported |
| `modelseal sandbox <script.py>` | Execute untrusted `trust_remote_code` script inside real Linux kernel `seccomp-bpf` sandbox (native Linux or Windows WSL2) & export OCI `seccomp.json` | `0` clean · `1` kernel-blocked / timeout / error |

---

## Concrete Examples

### 1. Catching a Spoofed Pickle Disguised as SafeTensors

```bash
modelseal scan ./suspicious_model.safetensors --policy enterprise-strict
```

Output (`exit code 1`):

```text
ModelSeal Pre-Deployment Gate [BLOCK] — /workspace/suspicious_model.safetensors
  Policy      : enterprise-strict (7a9c18e3b204...)
  Bundle Kind : classic_ml_artifact (1 files, 26 bytes)
  Scanners    : PickleVMScanner
  Severity    : critical=2 high=1 medium=0 low=0
  Latency     : 1.42 ms
  [BLOCK] [CRITICAL] MS-FMT-001: File Extension Spoofing / Format Mismatch (suspicious_model.safetensors)
  [BLOCK] [CRITICAL] MS-PKL-001: Arbitrary Code Execution Gadget in Pickle Stream (suspicious_model.safetensors)
  [BLOCK] [HIGH] MS-POL-001: Unsafe Model Serialization Format Blocked by Policy (suspicious_model.safetensors)
```

### 2. Full Enterprise Seal & Verify Workflow

```bash
# 1. Create Ed25519 release authority keypair
modelseal keygen --private-key keys/prod.priv.pem --public-key keys/prod.pub.pem

# 2. Scan + generate SARIF 2.1.0 + CycloneDX 1.6 ML-BOM + PR Markdown
modelseal scan ./llama-3-8b-safetensors \
  --policy regulated-fsi \
  --sarif report.sarif \
  --mlbom model.cdx.json \
  --markdown pr-gate.md

# 3. Seal into DSSE / in-toto Signed Model Passport
modelseal seal ./llama-3-8b-safetensors \
  --private-key keys/prod.priv.pem \
  --policy regulated-fsi \
  --out model_passport.intoto.json \
  --mlbom model.cdx.json

# 4. Verify before mounting weights into production GPU VRAM
modelseal verify ./llama-3-8b-safetensors model_passport.intoto.json \
  --public-key keys/prod.pub.pem \
  --policy regulated-fsi \
  --enforce-policy \
  --max-age-hours 720
```

### 3. Staging Quantization Safety-Drift Release Gate

```bash
modelseal seal ./qwen2.5-7b-awq \
  --private-key keys/prod.priv.pem \
  --policy enterprise-strict \
  --profile release \
  --endpoint http://127.0.0.1:8000/v1 \
  --model qwen2.5-7b-awq \
  --baseline-model qwen2.5-7b-fp16 \
  --out qwen_awq_passport.intoto.json
```

### 4. Programmatic Library Usage

```python
from modelseal import ModelAdmissionPipeline, generate_ed25519_keypair

generate_ed25519_keypair("prod.priv.pem", "prod.pub.pem")

pipeline = ModelAdmissionPipeline(policy="regulated-fsi")
result, passport = pipeline.seal("./approved-model", private_key_path="prod.priv.pem")

print(result.decision.verdict)          # GateVerdict.PASS
print(result.mlbom["specVersion"])      # "1.6"
print(result.to_sarif()["version"])     # "2.1.0"
```
