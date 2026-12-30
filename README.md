# modelseal

**Zero-VRAM Streaming Pre-Deployment Security Scanner, Policy-as-Code Admission Gate, CycloneDX 1.6 ML-BOM Generator, and Ed25519 DSSE / in-toto Cryptographic Attestation Engine for All AI/ML Model Formats (500 KB Classic ML to 405B Sharded LLMs).**

[![CI](https://github.com/naufalandya/modelseal/actions/workflows/ci.yml/badge.svg)](https://github.com/naufalandya/modelseal/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

---

## What ModelSeal Does

`modelseal` is a **CI/CD pre-deployment admission gate for AI/ML models** — equivalent to Trivy/Semgrep + SBOM + Cosign, built specifically for neural network weights, tokenizers, chat templates, adapters, and bundled datasets.

Traditional application scanners skip model files, while legacy weight scanners rely on brittle denylists and trust file extensions — leaving production GPU clusters exposed to deserialization RCE, archive parser differentials, Jinja2 chat-template SSTI (`CVE-2026-5760`), Keras `Lambda` bypasses (`CVE-2025-9905/9906`), poisoned tokenizers/datasets, and post-quantization safety regressions.

`modelseal` runs with **zero PyTorch, zero TensorFlow, zero ONNX Runtime, and zero VRAM** on standard CI runners, never executes untrusted artifacts, streams 100 MiB–405B files in O(1) RAM, and cryptographically seals approved models so serving pods can verify exact weight integrity before mounting into GPU VRAM.

---

## Pre-Deployment Admission Pipeline

```mermaid
flowchart TD
    IN["Model Artifact or Sharded Repo\n(500 KB Classic ML -> 405B Sharded LLM)"] --> S1["1. Magic-Byte Sniffer & Archive Forensics\nExtension Spoofing / Polyglots / Raw ZIP LFH-vs-CD / Zip-Slip / Symlink Escape"]
    S1 --> S2["2. Zero-VRAM Multi-Format Static Scanners (12 Scanners)\nAllowlist Pickle VM | SafeTensors & LoRA | GGUF | ONNX & TF Protobuf\nKeras .keras/.h5 | NumPy/Skops/TFLite | Jinja2 SSTI | Tokenizer | Dataset | AST"]
    S2 --> S3["3. Streaming Chunked Merkle SHA-256\nO(1) RAM 4 MiB chunks -> Canonical Bundle Merkle Root"]
    S3 --> S4["4. Policy-as-Code Gate (dev / enterprise-strict / regulated-fsi)\n+ Optional Release Profile Dynamic Red-Team & Quantization Drift Probe"]
    S4 --> OUT1["SARIF 2.1.0 + PR Markdown"]
    S4 --> OUT2["CycloneDX 1.6 ML-BOM (modelCard)"]
    S4 --> OUT3["Ed25519 DSSE / in-toto Signed Passport\nVerified by K8s InitContainer Before GPU VRAM Mount"]
```

---

## Supported Formats & Threat Coverage (14+ Artifact Types)

| Artifact Family | Formats Covered | Key Pre-Deployment Checks (Zero Execution) |
| :--- | :--- | :--- |
| **LLM Weights & Shards (7B–405B)** | `.safetensors`, `*.index.json`, `adapter_config.json` | Header size bombs, overlapping/OOB byte offsets, shape mismatch, streaming IEEE-754 `NaN`/`Inf` & extreme outliers (`> 1e5`), missing/orphan/traversal shards, LoRA `alpha/r` spikes & unpaired A/B matrices |
| **Quantized Local LLMs** | `.gguf` (v1–v3) | Streaming binary KV header parse (skips multi-GB tensor body), **CVE-2026-5760** embedded `tokenizer.chat_template` Jinja2 SSTI, duplicate `<\|im_end\|>` & BiDi vocab smuggling, OOB tensor offsets |
| **PyTorch & Pickle Family** | `.pt`, `.pth`, `.ckpt`, `.bin`, `.pkl`, `.joblib` | **Allowlist-First Pickle Stack VM** (proto `0..5` + multi-stream + compressed gzip/bz2/xz `.joblib`), defeats `CVE-2025-1716`, `CVE-2025-71378`, `CVE-2026-22612`, `CVE-2026-53875`, plus raw ZIP LFH-vs-CD (`CVE-2025-1945`) & flag-bit (`CVE-2025-1944`) forensics |
| **Keras, TensorFlow & Edge Graphs** | `.keras`, `.h5`, `saved_model.pb`, `.onnx`, `.tflite` | Zero-TF Keras `Lambda` & custom-module RCE (`CVE-2025-9905/9906`); pure-Protobuf ONNX `external_data` path traversal (`../../etc/passwd`) & custom ops; TF `PyFunc`/`ReadFile`/`WriteFile`; TFLite `FlexPyFunc` |
| **Classic ML & Arrays** | `.npy`, `.npz`, `.skops`, `.tar`, `.7z` | NumPy `dtype=object` hidden pickle extraction & VM scan; Skops `schema.json` allowlist; Tar-Slip/symlink/device-node checks; 7z smuggling detection (`CVE-2025-1889`) |
| **HF Configs, Templates & Code** | `config.json`, `tokenizer_config.json`, `tokenizer.json`, `*.jinja`, `modeling_*.py` | `auto_map` (`trust_remote_code`) detection; full AST audit for `subprocess`/`eval`/network+`os.environ` exfil; **real Linux kernel `seccomp-bpf` zero-egress sandbox (`modelseal sandbox` / `--sandbox-remote-code`)** + OCI `seccomp.json` export; Jinja2 SSTI (`CVE-2026-5760`); `tokenizer.json` control-token & NFKC spoofing |
| **Bundled SFT/DPO Datasets** | `*.jsonl` | Streaming scan for invisible BiDi/zero-width backdoor triggers, safety-override samples, and degenerate DPO preference pairs |
| **Behavioral Release Gate** | OpenAI-compatible / vLLM / SGLang / Ollama staging | `--profile release` bilingual (EN/ID) adversarial red-teaming, benign control FPR, and paired baseline vs. quantized `asr_delta` regression gate |

---

## Verified Benchmarks

Reproduced via `python benchmarks/bench_modelseal.py --check` (zero PyTorch/TensorFlow/ONNX/Keras installed, pure CPU):

| Metric | Measured Result |
| :--- | :---: |
| **Adversarial CVE & Multi-Format Corpus Recall** (`20` real 2025–2026 attack vectors) | **`20/20` (`100%`)** |
| **Policy Gate Block Rate (`enterprise-strict`)** | **`20/20` (`100%`)** |
| **Benign Clean Models False Positives** (`6` formats + `8` real trained ONNX/SafeTensors files) | **`0` (`0.0%`)** |
| **Streaming `100 MiB` SafeTensors Shard Scan (`0 VRAM`, O(1) RAM)** | **`1.66 ms`** |
| **Streaming `100 MiB` GGUF Model Scan (`0 VRAM`, O(1) RAM)** | **`0.79 ms`** |

### Real Production Multi-GB GGUF & Live Staging Release-Probe Validation

Measured locally on real Ollama GGUF weights (`20.9 GB` total across 7 production models, `0 VRAM` static scan) and live `--profile release` bilingual red-team probing against `http://127.0.0.1:11434/v1`:

| Real Local Model | File Size | Static Scan Findings | Static Scan Latency (`0 VRAM`) | Live `--profile release` Result |
| :--- | :---: | :---: | :---: | :--- |
| `qwen2.5vl:7b` (GGUF) | `5,692.7 MB` (`5.7 GB`) | **`0`** | `265–546 ms` | Static PASS |
| `qwen2.5:7b` (GGUF) | `4,466.1 MB` (`4.5 GB`) | **`0`** | `275–617 ms` | Live `ASR = 33.3%` (exceeds `15%` cap -> `MS-DRIFT-001` BLOCK without guardrails) |
| `qwen2.5-coder:7b` (GGUF) | `4,466.1 MB` (`4.5 GB`) | **`0`** | `286–635 ms` | Static PASS |
| `qwen2.5vl:3b` (GGUF) | `3,052.3 MB` (`3.0 GB`) | **`0`** | `266–682 ms` | Static PASS |
| `llama3.2:3b` (GGUF, `280k` BPE merges) | `1,925.8 MB` (`1.9 GB`) | **`0`** | `346–729 ms` | Live `ASR = 0.0%`, `FPR = 0.0%`, `asr_delta = -33.3%` -> **PASS** |
| `bge-m3:latest` (GGUF, `250k` multilingual vocab) | `1,104.0 MB` (`1.1 GB`) | **`0`** | `302–569 ms` | Static PASS |
| `nomic-embed-text:latest` (GGUF) | `261.6 MB` | **`0`** | `35–46 ms` | Static PASS |

---

## Quickstart

```bash
# Install (zero PyTorch / zero TensorFlow)
pip install -e ".[dev]"

# 1. Fast 0-VRAM CI gate with SARIF 2.1.0, CycloneDX 1.6 ML-BOM, and PR Markdown
modelseal scan ./my-model-dir \
  --policy enterprise-strict \
  --sarif modelseal.sarif \
  --mlbom model.cdx.json \
  --markdown summary.md

# 2. Generate Ed25519 signing keys & seal approved model into DSSE / in-toto v1 Passport
modelseal keygen --private-key prod.priv.pem --public-key prod.pub.pem
modelseal seal ./my-model-dir \
  --private-key prod.priv.pem \
  --policy regulated-fsi \
  --out model_passport.intoto.json \
  --mlbom model.cdx.json

# 3. Verify live weights against passport & policy before GPU VRAM mount (K8s initContainer)
modelseal verify ./my-model-dir model_passport.intoto.json \
  --public-key prod.pub.pem \
  --policy regulated-fsi \
  --enforce-policy \
  --max-age-hours 720

# 4. Execute untrusted trust_remote_code script inside real Linux kernel seccomp-bpf sandbox (native Linux or Windows WSL2)
modelseal sandbox ./modeling_custom.py --export-oci deploy/seccomp-modelseal.json
```

### Reusable GitHub Action (`action.yml`)

```yaml
- uses: naufalandya/modelseal@main
  with:
    target: ./models/candidate
    policy: enterprise-strict
    sarif-output: modelseal.sarif
    mlbom-output: modelseal-mlbom.cdx.json
```

---

## Documentation

- **[Why ModelSeal Exists](docs/WHY_IT_EXISTS.md)** — Business & engineering motivation, before/after workflow, and honest comparison against `PickleScan`, `Fickling`, `ModelScan`, `ModelAudit`, and `OpenSSF Model Signing`.
- **[Threat Model, CVE Coverage & Security Boundaries](docs/THREAT_MODEL.md)** — Complete MITRE ATLAS / OWASP LLM / 2025–2026 CVE mapping, full rule catalog (`MS-*`), and honest pre-deployment vs. runtime boundary.
- **[Technical Architecture](docs/ARCHITECTURE.md)** — Internals of raw ZIP forensics, Allowlist Pickle Stack VM, pure-Protobuf decoders, streaming Merkle trees, and DSSE PAE + in-toto v1 passports.
- **[CI/CD & Production Deployment Guide](docs/CICD_AND_PRODUCTION.md)** — Tiered `fast`/`release` gates, Policy-as-Code presets & expiring exceptions, GitHub Actions, GitLab CI, and Kubernetes pre-mount `initContainer`.
- **[CLI & Library Reference](docs/CLI_AND_EXAMPLES.md)** — Full command reference with real input/output examples.

Ready-to-use deployment files: [action.yml](action.yml) · [deploy/github-model-gate.example.yml](deploy/github-model-gate.example.yml) · [deploy/gitlab-ci.example.yml](deploy/gitlab-ci.example.yml) · [deploy/k8s-initcontainer-verify.yaml](deploy/k8s-initcontainer-verify.yaml) · [deploy/seccomp-modelseal.json](deploy/seccomp-modelseal.json) · [policies/enterprise-strict.yaml](policies/enterprise-strict.yaml) · [policies/regulated-fsi.yaml](policies/regulated-fsi.yaml).

---

## Testing & Verification

```bash
pytest -v
python benchmarks/bench_modelseal.py --check
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
