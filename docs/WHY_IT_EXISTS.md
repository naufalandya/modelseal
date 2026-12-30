# Why ModelSeal Exists

## 1. The Blind Spot in Modern AI Deployment Pipelines

Standard CI/CD security stacks — SAST (Semgrep, CodeQL), SCA (Dependabot, Snyk), and container scanners (Trivy, Grype) — were built for **source code and OS packages**. They treat AI/ML model artifacts (`.safetensors`, `.gguf`, `.onnx`, `.pt`, `.keras`, `.h5`, `.joblib`, `tokenizer_config.json`) as opaque binary blobs.

In reality, **AI model artifacts are executable supply-chain inputs**:

- **Loading a model can execute arbitrary code immediately.** Legacy formats (PyTorch `.pt`/`.bin`, `.pkl`, compressed `.joblib`, NumPy `dtype=object`, Keras `.h5`/`.keras` `Lambda` layers, TensorFlow `PyFunc`) invoke deserialization hooks or custom code before a single inference token is generated.
- **Metadata & templates are now RCE vectors.** In 2026, `CVE-2026-5760` (CVSS 9.8) showed that a single malicious Jinja2 `tokenizer.chat_template` embedded inside a `.gguf` file or `tokenizer_config.json` yields remote code execution on inference servers (SGLang, LiteLLM) that render chat templates unsandboxed.
- **Format-spoofing and archive parser differentials defeat legacy scanners.** Attackers disguise malicious pickles with `.safetensors` or `.onnx` extensions (`CVE-2025-1889`), mismatch ZIP Local File Header vs. Central Directory filenames (`CVE-2025-1945`), flip encryption flag bits (`CVE-2025-1944`), or wrap payloads in 7-Zip archives.
- **Denylist scanners lose an endless cat-and-mouse game.** Blocking `os.system` and `subprocess` leaves hundreds of stdlib execution gadgets open (`pip.main` in `CVE-2025-1716`, `cProfile.runctx` in `CVE-2025-71378`, `pty.spawn`, `ctypes`, `__builtins__` aliasing in `CVE-2026-22612`, and unknown future gadgets in `CVE-2026-53875`).
- **Quantization and fine-tuning silently degrade safety.** A baseline FP16 model may pass red-teaming while its AWQ/GPTQ/GGUF INT4 candidate drops safety alignment (*quantization safety drift*), or a bundled SFT/DPO `.jsonl` dataset carries invisible BiDi backdoor triggers.
- **Production GPU clusters cannot trust "it was scanned last week."** Without cryptographic binding between the scan verdict, the active security policy, and every weight shard on disk, a 1-byte weight tamper or dropped `modeling_evil.py` file in object storage goes unnoticed at pod startup.

---

## 2. Before vs. After ModelSeal

| Stage | Without ModelSeal | With ModelSeal |
| :--- | :--- | :--- |
| **PR / Model Ingestion** | Teams manually check Hugging Face repo cards or run ad-hoc denylist scripts that miss GGUF templates, Keras Lambdas, and spoofed extensions. | Single `modelseal scan` (0 VRAM, `< 5s` on standard CI runners) sniffs true magic bytes, runs 12 static format scanners, and blocks violations via `policy.yaml`. |
| **Large Sharded Models (70B–405B)** | Scanners OOM trying to load 150–800 GB weights into RAM or skip multi-shard index verification. | Streaming header/metadata parsers + `4 MiB` chunked Merkle SHA-256 audit `100 MiB` SafeTensors in `~2 ms` and `100 MiB` GGUF in `~1.5 ms` with constant RAM. |
| **Compliance & Audit** | Manual spreadsheets tracking model architecture, license, shard hashes, and security findings. | Automatic **CycloneDX 1.6 ML-BOM (`modelCard`)** and **SARIF 2.1.0** uploaded straight to GitHub Code Scanning. |
| **Staging Release Gate** | Quantized checkpoints promoted on latency/perplexity alone without safety regression checks. | `--profile release` runs bilingual adversarial & benign-control probes comparing baseline vs. quantized candidate (`ASR`, `FPR`, `asr_delta`). |
| **GPU VRAM Mount (Production)** | Serving pod mounts whatever files currently sit on the PVC/S3 bucket. | Kubernetes `initContainer` runs `modelseal verify` against the **Ed25519 DSSE / in-toto Signed Model Passport** and policy SHA-256 before vLLM/Triton starts. |

---

## 3. Honest Comparison Against Existing Open-Source Tools

| Capability | `PickleScan` | `Fickling` | `Protect AI ModelScan` | `Promptfoo ModelAudit` | `OpenSSF Model Signing` | **`modelseal`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Allowlist-First Pickle Stack VM** (blocks unknown zero-day stdlib gadgets) | No (denylist) | Partial (AST heuristics) | No (denylist) | Partial | No | **Yes** |
| **Raw ZIP LFH-vs-CD & Flag-Bit Forensics** (`CVE-2025-1944/1945`) | Patched late | No | Limited | Yes | No | **Yes** |
| **Magic-Byte Extension Spoofing & Polyglot Detection** (`CVE-2025-1889`) | Limited | No | Limited | Yes | No | **Yes** |
| **GGUF Streaming + Embedded Jinja2 `chat_template` SSTI** (`CVE-2026-5760`) | No | No | No | Partial | No | **Yes** |
| **HF `tokenizer.json` Control-Token & NFKC Spoofing** | No | No | No | No | No | **Yes** |
| **Zero-TF/Zero-ONNX Pure Wire Parsers** (ONNX, TF, Keras `.keras`/`.h5`, TFLite, NumPy, Skops) | No | No | Requires heavy deps for some | Multi-format | N/A | **Yes (Zero PyTorch/TF)** |
| **SafeTensors Sharded Topology + Streaming `NaN`/`Inf`/Outlier + LoRA Audit** | No | No | No | Partial | Hashing only | **Yes** |
| **Bundled SFT/DPO `.jsonl` Data-Poisoning Scan** | No | No | No | No | No | **Yes** |
| **Declarative Policy-as-Code (`dev`/`enterprise-strict`/`regulated-fsi`) + Expiring Exceptions** | No | No | Basic | Basic | No | **Yes** |
| **Stage-4 Dynamic Bilingual Red-Team & Quantization Drift (`--profile release`)** | No | No | No | No | No | **Yes** |
| **CycloneDX 1.6 ML-BOM (`modelCard`) + SARIF 2.1.0** | No | No | SARIF only | SARIF/JSON | No | **Yes (Both)** |
| **Ed25519 DSSE / in-toto Signed Passport + Pre-VRAM `verify`** | No | No | No | No | Sigstore/OMS | **Yes (Built-In)** |

> **Honest note on OpenSSF Model Signing (Sigstore):** If your organization already runs an enterprise Sigstore / Fulcio / Rekor keyless OIDC signing stack, `modelseal`'s in-toto v1 + DSSE attestation model aligns cleanly with it; `modelseal` ships built-in offline Ed25519 DSSE signing so teams can enforce cryptographic admission gates immediately without external PKI infrastructure.
