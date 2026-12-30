# modelseal

**Zero-VRAM Streaming Pre-Deployment Security Scanner, Policy-as-Code Admission Gate, CycloneDX 1.6 ML-BOM Generator, and Ed25519 DSSE / in-toto Cryptographic Attestation Engine for All AI/ML Model Formats (500 KB Classic ML to 405B Sharded LLMs).**

[![CI](https://github.com/naufalandya/modelseal/actions/workflows/ci.yml/badge.svg)](https://github.com/naufalandya/modelseal/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

---

## Why ModelSeal Exists

Model artifacts are executable attack surfaces, not passive data blobs. Legacy static scanners (`PickleScan`, `ModelScan`, `Fickling`) rely on **denylists**, trust file extensions, ignore Jinja2 `chat_template` SSTI inside GGUF/tokenizer configs, or require heavy framework runtimes — leading to repeated 2025–2026 bypasses (`CVE-2025-1716`, `CVE-2025-1889`, `CVE-2025-1944`, `CVE-2025-1945`, `CVE-2025-71378`, `CVE-2025-9905/9906`, `CVE-2026-22612`, `CVE-2026-53875`, `CVE-2026-5760`).

**`modelseal`** replaces fragmented scripts with one **zero-PyTorch, zero-TensorFlow, zero-VRAM pre-deployment CI/CD gate**:

1. **Content-First Magic-Byte Sniffer & Archive Forensics:** Never trusts file extensions. Parses raw ZIP Local File Headers + Central Directory entries directly to catch header-name mismatches (`CVE-2025-1945`), flag-bit manipulation (`CVE-2025-1944`), shadowing duplicates, Zip-Slip, zip-bombs, polyglots, and 7z smuggling.
2. **Allowlist-First Pickle Stack VM:** Symbolically traces opcodes across protocols `0..5` and concatenated multi-streams. Only safe tensor-reconstruction globals pass; unknown stdlib gadgets are blocked by default.
3. **12+ Formats, Streaming O(1) RAM (500 KB → 405B):** SafeTensors (sharded index topology + offset overlap + streaming IEEE-754 `NaN`/`Inf` sampling + LoRA scaling/pairing), GGUF v1–v3 (KV/vocab/OOB + embedded `chat_template`), pure-Protobuf ONNX (`external_data` path traversal + custom ops) & TensorFlow SavedModel (`PyFunc`/`WriteFile`), Keras `.keras`/`.h5` (`Lambda` RCE without importing TensorFlow), NumPy `.npy`/`.npz` (`dtype=object` hidden pickle), Skops, TFLite, Jinja2 `chat_template` SSTI (`CVE-2026-5760`), and `trust_remote_code` AST auditing.
4. **Tiered CI/CD Gate + Cryptographic Model Passport:** Evaluates declarative `policy.yaml` (`dev`, `enterprise-strict`, `regulated-fsi`), optionally runs bilingual dynamic red-team & quantization safety-drift probes (`--profile release`), emits **SARIF 2.1.0** + **CycloneDX 1.6 ML-BOM (`modelCard`)**, and seals an **Ed25519 DSSE / in-toto v1 Model Passport** verified before weights are mounted into production GPU VRAM.

---

## Pre-Deployment Admission Architecture

```mermaid
flowchart TD
    IN["Model Artifact or Sharded Repo\n(500 KB Classic ML -> 405B LLM)"] --> S1["1. Magic-Byte Sniffer & Archive Forensics\nExtension Spoofing / Polyglots / Raw ZIP LFH-vs-CD / Zip-Slip / Symlink Escape"]
    S1 --> S2["2. Zero-VRAM Multi-Format Static Scanners\nAllowlist Pickle VM | SafeTensors & LoRA | GGUF | ONNX & TF Protobuf\nKeras .keras/.h5 | NumPy/Skops/TFLite | Jinja2 SSTI | trust_remote_code AST"]
    S2 --> S3["3. Streaming Chunked Merkle SHA-256\nO(1) RAM 4 MiB chunks -> Canonical Bundle Merkle Root"]
    S3 --> S4["4. Policy-as-Code Gate (dev / enterprise-strict / regulated-fsi)\n+ Optional Release Profile Dynamic Red-Team & Quantization Drift Probe"]
    S4 --> OUT1["SARIF 2.1.0 + PR Markdown"]
    S4 --> OUT2["CycloneDX 1.6 ML-BOM (modelCard)"]
    S4 --> OUT3["Ed25519 DSSE / in-toto Signed Passport\nVerified by K8s InitContainer Before GPU VRAM Mount"]
```

---

## Verified Benchmarks

Reproduced via `python benchmarks/bench_modelseal.py --check` (zero PyTorch/TensorFlow installed, pure CPU):

| Metric | Measured Result |
| :--- | :---: |
| **Adversarial CVE & Multi-Format Corpus Recall** (`18` attack payloads) | **`18/18` (`100%`)** |
| **Policy Gate Block Rate (`enterprise-strict`)** | **`18/18` (`100%`)** |
| **Total Scan Time for All `18` Adversarial Payloads** | **`109.97 ms`** |
| **Benign Clean Models False Positives** (`6` formats + `8` real trained ONNX/SafeTensors files) | **`0` (`0.0%`)** |
| **Streaming `100 MiB` SafeTensors Shard Scan (`0 VRAM`, O(1) RAM)** | **`2.17 ms`** |
| **Streaming `100 MiB` GGUF Model Scan (`0 VRAM`, O(1) RAM)** | **`1.45 ms`** |

---

## Quickstart

### 1. Install (Zero PyTorch / Zero TensorFlow)

```bash
pip install -e ".[dev]"
```

### 2. Scan a Model or Sharded Repo in CI (`--profile fast`, 0 VRAM)

```bash
modelseal scan ./my-model-dir \
  --policy enterprise-strict \
  --sarif modelseal-report.sarif \
  --mlbom modelseal-mlbom.cdx.json \
  --markdown modelseal-summary.md
```

### 3. Staging Release Gate with Quantization Safety-Drift Probe (`--profile release`)

```bash
modelseal scan ./qwen-awq-dir \
  --policy regulated-fsi \
  --profile release \
  --endpoint http://127.0.0.1:8000/v1 \
  --model qwen-awq \
  --baseline-model qwen-fp16
```

### 4. Seal & Verify Before GPU VRAM Mount

```bash
# Generate Ed25519 signing keys (once per release authority)
modelseal keygen --private-key prod.priv.pem --public-key prod.pub.pem

# Seal an approved model into a DSSE / in-toto v1 Signed Passport (refuses BLOCKED models!)
modelseal seal ./approved-model \
  --private-key prod.priv.pem \
  --policy regulated-fsi \
  --out model_passport.intoto.json \
  --mlbom model.cdx.json

# Verify inside K8s InitContainer / serving gateway before mounting into GPU VRAM
modelseal verify ./approved-model model_passport.intoto.json \
  --public-key prod.pub.pem \
  --policy regulated-fsi \
  --enforce-policy \
  --max-age-hours 720
```

### 5. Drop-In GitHub Action (`action.yml`) & Kubernetes Pre-Mount Gate

```yaml
- uses: naufalandya/modelseal@main
  with:
    target: ./artifacts/model
    policy: enterprise-strict
    sarif-output: modelseal.sarif
    mlbom-output: model.cdx.json
```

See [deploy/k8s-initcontainer-verify.yaml](deploy/k8s-initcontainer-verify.yaml) for the production Kubernetes `initContainer` verification manifest, [deploy/github-model-gate.example.yml](deploy/github-model-gate.example.yml) and [deploy/gitlab-ci.example.yml](deploy/gitlab-ci.example.yml) for drop-in CI/CD pipelines, and [policies/enterprise-strict.yaml](policies/enterprise-strict.yaml) / [policies/regulated-fsi.yaml](policies/regulated-fsi.yaml) for starter Policy-as-Code rules.

---

## Testing

```bash
pytest -v
python benchmarks/bench_modelseal.py --check
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
