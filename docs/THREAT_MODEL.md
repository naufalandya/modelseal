# Threat Model, CVE Coverage & Security Boundaries

## 1. Pre-Deployment AI Model Threat Taxonomy

`modelseal` defends the **Pre-Deployment Model Supply Chain** — every attack vector that travels inside a model file, archive, tokenizer, chat template, custom architecture script, LoRA adapter, bundled training dataset, or quantized release candidate before weights are mounted into production GPU VRAM.

| Threat Class | Real-World Attack Vector | Mapped Frameworks / CVEs | ModelSeal Rules |
| :--- | :--- | :--- | :--- |
| **Format Spoofing & Polyglots** | Disguising malicious pickle/ZIP as `.safetensors`/`.onnx`; appending trailing ZIP EOCD to valid weight files; 7z archive bypasses | `CVE-2025-1889`, MITRE `AML.T0010`, OWASP `LLM03` | `MS-FMT-001`, `MS-FMT-002`, `MS-ARC-008` |
| **Archive Parser Differentials** | ZIP Local File Header vs. Central Directory filename mismatch; encryption flag bit tampering; duplicate member shadowing; Zip-Slip/Tar-Slip; zip-bombs; symlink escapes | `CVE-2025-1944`, `CVE-2025-1945`, MITRE `AML.T0010`, OWASP `LLM03` | `MS-ARC-001` – `MS-ARC-009` |
| **Unsafe Deserialization (Pickle RCE)** | Arbitrary code execution via `pip.main`, `cProfile.runctx`, `pty.spawn`, `ctypes`, `__builtins__` STACK_GLOBAL + trailing BUILD, unknown stdlib gadgets, `EXT1..EXT4`, concatenated streams, compressed `.joblib`, NumPy `dtype=object` | `CVE-2025-1716`, `CVE-2025-71378`, `CVE-2026-22612`, `CVE-2026-53875`, OWASP `LLM03` | `MS-PKL-001` – `MS-PKL-005`, `MS-NPY-001`, `MS-SKP-001` |
| **Graph & Framework Code Execution** | Keras `.keras`/`.h5` `Lambda` layers & `safe_mode` bypasses; TensorFlow `PyFunc`/`ReadFile`/`WriteFile`; ONNX `external_data` path traversal (`../../etc/passwd`) & custom `PyOp`; TFLite `FlexPyFunc` | `CVE-2025-9905`, `CVE-2025-9906`, MITRE `AML.T0010`, OWASP `LLM03` | `MS-KRS-001`, `MS-KRS-002`, `MS-ONNX-001`, `MS-ONNX-002`, `MS-TF-001`, `MS-TFL-001` |
| **Jinja2 Chat-Template SSTI & Prompt Override** | `().__class__.__base__.__subclasses__()`, `cycler.__init__.__globals__`, `\|attr()` hex obfuscation inside `GGUF` metadata, `tokenizer_config.json`, or `*.jinja`; invisible BiDi overrides | `CVE-2026-5760` (CVSS 9.8), MITRE `AML.T0051`, OWASP `LLM01` / `LLM03` | `MS-TPL-001`, `MS-TPL-002` |
| **Tokenizer Vocabulary Poisoning** | Duplicate special tokens (`<\|im_end\|>`), chat/thought control tokens marked `special=false`, Unicode NFKC/homoglyph spoofing, BiDi/ZW tokens in GGUF & HF `tokenizer.json` | MITRE `AML.T0051`, OWASP `LLM01` | `MS-GGUF-002`, `MS-TOK-001`, `MS-TOK-002` |
| **`trust_remote_code` Backdoors** | `config.json` `auto_map` loading malicious `modeling_*.py` performing `subprocess`, `eval`/`exec`, or `os.environ` + network credential exfiltration | MITRE `AML.T0010`, OWASP `LLM03` | `MS-HF-001`, `MS-PY-001` – `MS-PY-003` |
| **Weight, Shard & LoRA Integrity** | SafeTensors header size bombs, overlapping/OOB byte offsets, shape mismatch, IEEE-754 `NaN`/`Inf`, extreme outliers (`> 1e5`), GGUF OOB offsets, missing/orphan/traversal shards in `index.json`, extreme LoRA `alpha/r` scaling & unpaired A/B matrices | MITRE `AML.T0018`, OWASP `LLM03` | `MS-ST-001` – `MS-ST-005`, `MS-LORA-001` – `MS-LORA-003`, `MS-GGUF-001`, `MS-GGUF-003`, `MS-BND-001` – `MS-BND-003` |
| **Training/Calibration Data Poisoning** | Invisible BiDi/ZW triggers, instruction-override rows, and corrupted/identical DPO preference pairs inside bundled SFT/DPO `.jsonl` datasets | MITRE `AML.T0020`, OWASP `LLM04` | `MS-DATA-001` – `MS-DATA-003` |
| **Quantization & Behavioral Safety Drift** | Post-quantization (AWQ/GPTQ/INT4/GGUF) or fine-tuning safety regression (`asr_delta`), excessive Attack Success Rate (`ASR`), or broken benign over-refusal (`FPR`) | MITRE `AML.T0018`, `AML.T0051`, OWASP `LLM01` | `MS-DRIFT-001` – `MS-DRIFT-003` |
| **Governance & Supply-Chain Tampering** | Banned legacy formats, unapproved/missing licenses, post-scan weight tampering, dropped unattested files, forged signatures, policy downgrade attacks | OWASP `LLM03` | `MS-POL-001`, `MS-POL-002`, DSSE Ed25519 Passport Verification |

---

## 2. Complete Rule ID Catalog

| Prefix | Domain | Key Rules |
| :--- | :--- | :--- |
| `MS-FMT-*` | Format & Polyglot | `001` Extension spoofing · `002` Trailing/embedded ZIP polyglot |
| `MS-ARC-*` | Archive Forensics | `001` ZIP LFH-vs-CD name mismatch · `002` Duplicate CD entry · `003` Flag-bit/encryption tamper · `004` Zip-Slip/Tar-Slip · `005` Symlink/device node escape · `006` Zip/gzip bomb DoS · `007` Nested archive · `008` 7z smuggling · `009` Corrupted archive |
| `MS-BND-*` | Sharded Bundle | `001` Missing index shards · `002` Orphan unindexed weight files · `003` Path traversal in `weight_map` |
| `MS-PKL-*` | Pickle Stack VM | `001` Known RCE gadget (CRITICAL) · `002` Non-allowlisted callable (HIGH) · `003` `EXT1..4` copyreg opcode · `004` Malformed bytecode · `005` Opcode DoS cap |
| `MS-ST-*` | SafeTensors | `001` Header bomb/truncation · `002` OOB/overlap/shape mismatch · `003` Streaming `NaN`/`Inf` · `004` Suspicious `__metadata__` · `005` Extreme weight outliers (`> 1e5`) |
| `MS-LORA-*` | LoRA Adapters | `001` Extreme `lora_alpha/r` ratio (`> 16x`) · `002` Unpaired `lora_A`/`lora_B` · `003` Missing base-model provenance |
| `MS-GGUF-*` | GGUF Binary | `001` Header/KV DoS or corruption · `002` Duplicate control tokens / BiDi vocab · `003` OOB tensor offset |
| `MS-ONNX-*` | ONNX Graph | `001` `external_data` path traversal · `002` Dangerous/non-standard custom op domain |
| `MS-TF-*` | TensorFlow | `001` Dangerous `PyFunc`/`ReadFile`/`WriteFile`/`SaveV2` graph ops |
| `MS-KRS-*` | Keras / HDF5 | `001` `Lambda` layer / dangerous module RCE · `002` Custom non-standard object/module |
| `MS-NPY-*` / `MS-SKP-*` / `MS-TFL-*` | Classic & Edge ML | `MS-NPY-001` `dtype=object` embedded pickle · `MS-SKP-001` Untrusted skops type · `MS-TFL-001` Dangerous TFLite Flex op |
| `MS-TPL-*` / `MS-TOK-*` | Templates & Tokenizers | `MS-TPL-001` Jinja2 SSTI · `MS-TPL-002` BiDi/prompt override · `MS-TOK-001` Control-token shadowing/non-special · `MS-TOK-002` NFKC/homoglyph/BiDi tokens |
| `MS-HF-*` / `MS-PY-*` / `MS-SBX-*` | Remote Code & Kernel Sandbox | `MS-HF-001` `auto_map` `trust_remote_code` · `MS-PY-001` Dangerous exec/import · `MS-PY-002` Network/credential exfil chain · `MS-PY-003` File write · `MS-SBX-001` Linux kernel `seccomp-bpf` blocked forbidden syscall · `MS-SBX-002` Sandbox timeout DoS · `MS-SBX-003` Runtime crash inside zero-egress sandbox |
| `MS-DATA-*` | SFT/DPO Datasets | `001` BiDi/ZW triggers · `002` Instruction-override samples · `003` Degenerate DPO preference pairs |
| `MS-DRIFT-*` | Dynamic Release | `001` ASR exceeds policy · `002` Quantization safety regression (`asr_delta`) · `003` Excessive benign FPR |
| `MS-POL-*` / `MS-DOS-*` | Policy & DoS | `MS-POL-001` Banned format · `MS-POL-002` License violation · `MS-DOS-001` Max files/depth exceeded |

---

## 3. Honest Security Boundaries (Pre-Deployment vs. Runtime)

No single tool eliminates every AI security risk across the entire lifecycle. Understanding the exact boundary between **Pre-Deployment Admission** and **Runtime Defense** is essential:

1. **What `modelseal` solves completely (Pre-Deployment / CI-CD):**
   - Supply-chain serialization attacks, archive/format spoofing, template SSTI, tokenizer tampering, `trust_remote_code` static auditing, weight corruption (`NaN`/`Inf`/overlap/shard mismatch), bundled dataset triggers, license/policy governance, ML-BOM provenance, quantization safety-drift gating, and cryptographic pre-mount verification.
2. **What cannot be proven purely from static weight bytes:**
   - **Stealthy semantic sleeper agents** hidden inside normal-looking FP16 matrices (e.g., an LLM trained to behave benignly on all standard prompts except a secret passphrase trigger). Static weight scanners catch structural/statistical anomalies; catching behavioral backdoors requires **Stage-4 dynamic red-teaming (`--profile release`)** plus **runtime guardrails**.
3. **What requires dedicated Runtime Controls (after the model is live):**
   - Live prompt injection, jailbreaks, and reversible PII redaction on user traffic (e.g., an LLM security proxy / PII vault).
   - Reasoning-trace `<think>` spoofing & overthinking loop DoS (streaming reasoning firewall).
   - Constrained-decoding FormatLock & JSON-Schema ReDoS attacks (grammar firewall).
   - Hidden prompt injections inside uploaded PDFs/Office docs/images for RAG/Vision pipelines (AI-CDR document disarming).
   - Agent cross-tool data exfiltration (MCP taint proxy & PR tool-spec blast-radius auditing).
   - OS kernel sandboxing (`seccomp-bpf`, zero network egress) when an organization explicitly chooses to execute untrusted `trust_remote_code` scripts.
   - Multi-tenant semantic cache poisoning & KV-cache timing isolation.

Use `modelseal` as the **mandatory cryptographic gatekeeper before weights enter GPU VRAM**, paired with runtime guardrails on live inference traffic for defense-in-depth.
