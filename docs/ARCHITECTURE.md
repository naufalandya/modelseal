# Technical Architecture

`modelseal` is designed around three strict engineering invariants:

1. **Zero Execution of Untrusted Artifacts:** `modelseal` never imports PyTorch, TensorFlow, ONNX Runtime, Keras, NumPy, or `pickle.loads()`. Every binary parser operates directly on bounded raw byte slices, wire formats, or static ASTs.
2. **O(1) Memory Streaming (500 KB to 405B+):** Large sharded SafeTensors checkpoints (hundreds of GB) and 100 GB+ GGUF files are inspected via bounded header/tail reads, targeted `seek()` sampling windows, and `4 MiB` chunked SHA-256 streaming — running comfortably on standard 4–7 GB RAM CI runners with **0 VRAM**.
3. **Clean Hexagonal Layering:** Core forensics, format scanners, policy evaluation, cryptographic attestation, and CI/CD reporters are cleanly decoupled so new formats or enterprise policy plugins drop in without touching core logic.

---

## Layer-by-Layer Design

```text
src/modelseal/
├── domain/
│   └── models.py                        # Immutable Severity, ModelFormat, Finding, ShardTopology, FormatScannerPort
├── core/
│   ├── magic_sniffer.py                 # Content-first 28-format sniffer, extension-spoofing & polyglot detector
│   ├── archive_inspector.py             # Raw-byte ZIP LFH+CD forensics, TAR/symlink/device guard, stream bomb cap
│   ├── merkle_hasher.py                 # 4 MiB streaming SHA-256 + RFC 6962 domain-separated Merkle tree
│   └── bundle_walker.py                 # Symlink-safe repo walker & sharded index.json topology verifier
├── scanners/
│   ├── pickle_vm.py                     # Allowlist-first symbolic Pickle Stack VM (proto 0..5 + multi-stream)
│   ├── safetensors_scanner.py           # Header bounds, overlap, streaming IEEE-754 NaN/Inf/outliers, LoRA audit
│   ├── gguf_scanner.py                  # Zero-VRAM GGUF v1-v3 KV/vocab/OOB parser + chat_template handoff
│   ├── protobuf_scanners.py             # Zero-dependency Protobuf wire decoders for ONNX & TF SavedModel
│   ├── keras_ml_scanners.py             # Zero-TF Keras .keras/.h5, NumPy .npy/.npz, Skops, TFLite scanners
│   ├── hf_code_template_scanner.py      # Jinja2 SSTI detector (CVE-2026-5760) + Python AST remote-code auditor
│   ├── tokenizer_and_dataset_scanners.py# HF tokenizer.json control/NFKC audit + SFT/DPO .jsonl poison scanner
│   └── registry.py                      # StaticScanEngine dispatching strictly by content-sniffed ModelFormat
├── policy/
│   ├── engine.py                        # Declarative policy.yaml gate, presets, license check, expiring exceptions
│   └── dynamic_probe.py                 # Stage-4 bilingual release-profile red-team & quantization drift prober
├── attestation/
│   ├── mlbom.py                         # CycloneDX 1.6 ML-BOM (`modelCard`) generator
│   └── passport.py                      # Ed25519 DSSE v1 PAE + in-toto Statement v1 seal & live disk verify
├── reporting/
│   └── reporters.py                     # SARIF 2.1.0 + GitHub PR Markdown & Mermaid summary renderers
├── pipeline.py                          # Unified ModelAdmissionPipeline (`fast` & `release` orchestrator)
└── interfaces/
    └── cli.py                           # 7-command CLI (inspect, scan, seal, verify, keygen, mlbom, init-policy)
```

---

## Key Algorithmic Details

### 1. Raw-Byte ZIP Forensics (`archive_inspector.py`)
Python's built-in `zipfile` module reads the Central Directory (`PK\x01\x02`) and ignores conflicting metadata in Local File Headers (`PK\x03\x04`) — the exact differential exploited in `CVE-2025-1944` and `CVE-2025-1945`. `HardenedArchiveInspector` locates the End-of-Central-Directory (including ZIP64 locators), parses every Central Directory entry, seeks directly to each entry's `lfh_offset`, and cross-verifies:
- `local_header_name == central_dir_name`
- `(lfh_flags & 0x0001) == (cd_flags & 0x0001)` (detecting fake encryption bit manipulation)
- Duplicate member shadowing across the Central Directory
- Path traversal (`../`, `..\\`, leading `/`, Windows drive letters, null bytes) on **both** names
- Compression ratio & expanded size caps (including `gzip`/`bz2`/`xz` stream caps)

### 2. Allowlist-First Pickle Stack VM (`pickle_vm.py`)
Instead of maintaining a brittle denylist of dangerous modules, `inspect_pickle_bytes` simulates the Pickle stack and memo table (`PUT`/`MEMOIZE`/`GET`/`BINGET`) across `pickletools.genops`:
- Dynamically resolves `STACK_GLOBAL` operands from the symbolic stack (catching `__builtins__` and memoized obfuscation — `CVE-2026-22612`).
- Tracks `GLOBAL`, `INST`, `OBJ`, `REDUCE`, `NEWOBJ`, `NEWOBJ_EX`, `BUILD`, and `EXT1..4`.
- Allows only verified tensor/state-dict constructors (`torch._utils._rebuild_tensor_v2`, `collections.OrderedDict`, `torch.FloatStorage`, `numpy._core.multiarray._reconstruct`, etc.).
- Classifies known RCE modules/builtins as **`CRITICAL` (`MS-PKL-001`)** and **any unknown non-allowlisted callable as `HIGH` (`MS-PKL-002`)**.
- Continues scanning concatenated multi-stream payloads placed after `STOP` (`0x2E`).

### 3. Domain-Separated Streaming Merkle Root (`merkle_hasher.py`)
Each file is streamed in `4 MiB` chunks to produce both linear `sha256` and a binary Merkle root (`SHA256(0x00 || chunk_hash)` leaves, `SHA256(0x01 || left || right)` internal nodes — immune to second-preimage attacks). Bundle-level hashing sorts `(relative_path, file_merkle_root, size_bytes)` deterministically and hashes multiple shards concurrently via a bounded `ThreadPoolExecutor`.

### 4. DSSE v1 + in-toto Statement v1 Passport (`passport.py`)
`seal_model_passport` refuses to sign any `BLOCK` verdict. For approved models, it constructs an in-toto v1 statement binding:
- The bundle Merkle root and every individual file's `(relative_path, sha256, merkle_sha256, size_bytes)`
- The policy name and canonical `policy_sha256`
- The ML-BOM digest and optional dynamic safety-drift metrics
- An **Ed25519 signature over DSSE v1 Pre-Authentication Encoding (`PAE`)** (`DSSEv1 <len(type)> <type> <len(payload)> <payload>`), preventing payload-type confusion attacks.

`verify_model_passport` checks the cryptographic signature, verifies verdict eligibility, optionally enforces `policy_sha256` equality (anti-downgrade) and `max_age_hours` freshness, and re-hashes the live model directory on disk to prove zero files were modified, added, or deleted.
