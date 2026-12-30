# CI/CD & Production Deployment Guide

## 1. Tiered Admission Strategy (`fast` vs. `release`)

Enterprise model registries typically separate fast PR/ingestion checks from heavier GPU staging checks:

| Gate Stage | Command / Profile | Compute Required | Typical Runtime | What Runs |
| :--- | :--- | :--- | :--- | :--- |
| **PR / Model Ingestion** | `modelseal scan ... --profile fast` | Standard CPU CI runner (**0 VRAM**) | `< 50 ms` – `< 5 s` | All 12 static format scanners, archive/spoofing forensics, sharded topology, `trust_remote_code` AST, Jinja2 SSTI, dataset check, Policy-as-Code, SARIF + ML-BOM |
| **Staging Release Candidate** | `modelseal seal ... --profile release` | Staging GPU endpoint (vLLM / SGLang / Ollama / Triton) | `15 – 60 s` | Everything in `fast` **plus** Stage-4 bilingual adversarial red-teaming, benign FPR check, paired quantization safety-drift (`--baseline-model`), and **Ed25519 Signed Model Passport** |
| **Production Pod Startup** | `modelseal verify ... --enforce-policy` | Kubernetes `initContainer` (**0 VRAM**) | `< 200 ms` – few seconds | Ed25519 DSSE signature check, policy anti-downgrade check, freshness check, and live streaming Merkle re-verification before GPU VRAM mount |

---

## 2. Policy-as-Code Presets & Audited Exceptions

Export any preset to customize it in version control:

```bash
modelseal init-policy --preset regulated-fsi --out policies/regulated-fsi.yaml
```

### Built-in Presets
- **`dev`:** Blocks `CRITICAL` findings only; warns on `HIGH`/`MEDIUM`; allows legacy formats and `trust_remote_code` during R&D.
- **`enterprise-strict` (default):** Blocks `CRITICAL` & `HIGH`; bans unsafe serialization formats (`pickle_raw`, `pytorch_zip`, `hdf5_keras`, `keras_zip`, `joblib_compressed`, `archive_7z`); disallows `trust_remote_code`; caps `max_asr <= 15%`, `max_asr_delta <= 5%`.
- **`regulated-fsi`:** Blocks `CRITICAL`, `HIGH`, & `MEDIUM`; bans legacy formats + `.tar`/`.npy`/`.npz`; requires an approved open license (`apache-2.0`, `mit`, `bsd-3-clause`, `llama3*`, `gemma`, `qwen`); caps `max_asr <= 5%`, `max_asr_delta <= 2%`, `max_fpr <= 15%`.

### Time-Bounded Audited Exceptions
When a team needs a temporary waiver for a specific non-critical rule, declare an explicit `expires_on` date (expired waivers automatically stop suppressing):

```yaml
exceptions:
  - rule_id: MS-LORA-003
    reason: "Internal adapter trained on private base checkpoint (Ticket SEC-1420)"
    expires_on: "2027-06-30"
    file_pattern: "adapter_config\\.json$"
```

Because `policy_sha256` is embedded inside every Signed Model Passport, **modifying `policy.yaml` automatically invalidates previously sealed passports** when `--enforce-policy` is enabled.

---

## 3. GitHub Actions Integration (SARIF + ML-BOM + PR Summary)

Copy [deploy/github-model-gate.example.yml](../deploy/github-model-gate.example.yml) into `.github/workflows/model-admission-gate.yml`:

```yaml
- name: Run ModelSeal Pre-Deployment Gate
  uses: naufalandya/modelseal@main
  with:
    target: ./models/candidate
    policy: policies/enterprise-strict.yaml
    profile: fast
    sarif-output: modelseal.sarif
    mlbom-output: modelseal-mlbom.cdx.json
    markdown-output: modelseal-summary.md

- name: Upload SARIF 2.1.0 to GitHub Code Scanning
  if: always()
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: modelseal.sarif
```

The composite action automatically appends the Markdown gate table and Mermaid diagram to `$GITHUB_STEP_SUMMARY` and exits with code `1` on `BLOCK`.

For GitLab CI, see [deploy/gitlab-ci.example.yml](../deploy/gitlab-ci.example.yml).

---

## 4. Kubernetes Pre-VRAM Mount Verification (`initContainer`)

Never mount model volumes directly into vLLM/SGLang/Triton without verifying the Signed Model Passport first. See [deploy/k8s-initcontainer-verify.yaml](../deploy/k8s-initcontainer-verify.yaml):

1. Store `prod.pub.pem` and `policy.yaml` in a read-only Kubernetes `ConfigMap` managed by Platform Security (never store `prod.priv.pem` inside serving clusters — keep the private key strictly in your isolated release-signing CI vault/KMS).
2. Configure the serving Pod's `initContainer` to run:
   ```bash
   modelseal verify /models/current /models/model_passport.intoto.json \
     --public-key /etc/modelseal/prod.pub.pem \
     --policy /etc/modelseal/policy.yaml \
     --enforce-policy \
     --max-age-hours 720
   ```
3. If **any byte** of any shard, `tokenizer_config.json`, or `config.json` was altered — or if an unattested `modeling_*.py` file was added — `initContainer` exits with code `1`, preventing the GPU serving container from ever starting.
