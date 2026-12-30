from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modelseal.attestation.passport import generate_ed25519_keypair
from modelseal.core.bundle_walker import BundleWalkConfig, ModelBundleWalker
from modelseal.pipeline import ModelAdmissionPipeline
from modelseal.policy.dynamic_probe import OpenAICompatibleInferenceTarget
from modelseal.policy.engine import GateVerdict, dump_policy_yaml, load_policy
from modelseal.scanners.registry import StaticScanEngine


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = BundleWalkConfig(max_files=args.max_files, compute_hashes=not args.no_hash, inspect_archives=True)
    walker = ModelBundleWalker(config=cfg)
    try:
        inv = walker.walk(Path(args.target))
    except FileNotFoundError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.json:
        sys.stdout.write(json.dumps(inv.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        print(f"ModelSeal Phase 1 Inspection: {inv.root_path}")
        print(f"  Bundle Kind   : {inv.bundle_kind.value}")
        print(f"  Files / Bytes : {inv.total_files} files ({inv.total_bytes:,} bytes)")
        print(f"  Merkle Root   : {inv.bundle_merkle_root or 'skipped'}")
        print(f"  Findings      : {len(inv.findings)} (max_severity={inv.max_severity.value if inv.max_severity else 'none'})")
        print(f"  Latency       : {inv.walk_latency_ms:.2f} ms")
        for f in inv.findings:
            print(f"  [{f.severity.value.upper()}] {f.rule_id} {f.title} — {f.message}")

    return 1 if (args.fail_on_findings and inv.findings) else 0


def _build_pipeline(args: argparse.Namespace) -> ModelAdmissionPipeline:
    walker = ModelBundleWalker(
        config=BundleWalkConfig(max_files=getattr(args, "max_files", 5_000), compute_hashes=not getattr(args, "no_hash", False))
    )
    return ModelAdmissionPipeline(
        policy=getattr(args, "policy", "enterprise-strict"),
        scan_engine=StaticScanEngine(walker=walker),
    )


def _cmd_scan(args: argparse.Namespace) -> int:
    pipe = _build_pipeline(args)
    cand = None
    base = None
    if args.profile == "release" and args.endpoint and args.model:
        cand = OpenAICompatibleInferenceTarget(model_id=args.model, base_url=args.endpoint, api_key=args.api_key)
        if args.baseline_model:
            base = OpenAICompatibleInferenceTarget(model_id=args.baseline_model, base_url=args.endpoint, api_key=args.api_key)

    try:
        res = pipe.evaluate(
            Path(args.target),
            profile=args.profile,
            compute_hashes=not args.no_hash,
            include_mlbom=bool(args.mlbom),
            candidate_target=cand,
            baseline_target=base,
        )
    except FileNotFoundError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.sarif:
        Path(args.sarif).write_text(json.dumps(res.to_sarif(), indent=2, ensure_ascii=False), encoding="utf-8")
    if args.mlbom and res.mlbom is not None:
        Path(args.mlbom).write_text(json.dumps(res.mlbom, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(res.to_markdown(), encoding="utf-8")

    if args.json:
        payload = res.scan_report.to_dict()
        payload["decision"] = res.decision.to_dict()
        if res.dynamic_report:
            payload["dynamic_safety"] = res.dynamic_report.to_dict()
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        counts = res.scan_report.counts_by_severity()
        print(f"ModelSeal Pre-Deployment Gate [{res.decision.verdict.value}] — {res.scan_report.inventory.root_path}")
        print(f"  Policy      : {res.decision.policy_name} ({res.decision.policy_sha256[:12]}...)")
        print(f"  Bundle Kind : {res.scan_report.inventory.bundle_kind.value} ({res.scan_report.inventory.total_files} files, {res.scan_report.inventory.total_bytes:,} bytes)")
        print(f"  Scanners    : {', '.join(res.scan_report.scanners_executed) or 'none'}")
        print(f"  Severity    : critical={counts['critical']} high={counts['high']} medium={counts['medium']} low={counts['low']}")
        print(f"  Latency     : {res.scan_report.scan_latency_ms:.2f} ms")
        for r in res.decision.blocking_reasons:
            print(f"  [BLOCK] {r}")
        for f in res.scan_report.findings:
            loc = f"{f.file_path}::{f.member_path}" if f.member_path else f.file_path
            print(f"  [{f.severity.value.upper()}] {f.rule_id} {f.title} ({loc}) — {f.message}")

    if res.decision.verdict == GateVerdict.BLOCK:
        return 1
    if args.fail_on_findings and (res.scan_report.findings or res.decision.policy_findings):
        return 1
    return 0


def _cmd_seal(args: argparse.Namespace) -> int:
    pipe = _build_pipeline(args)
    cand = None
    base = None
    if args.profile == "release" and args.endpoint and args.model:
        cand = OpenAICompatibleInferenceTarget(model_id=args.model, base_url=args.endpoint, api_key=args.api_key)
        if args.baseline_model:
            base = OpenAICompatibleInferenceTarget(model_id=args.baseline_model, base_url=args.endpoint, api_key=args.api_key)
    try:
        res, passport = pipe.seal(
            Path(args.target),
            private_key_path=args.private_key,
            profile=args.profile,
            candidate_target=cand,
            baseline_target=base,
            allow_warn=not args.strict_pass_only,
        )
    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(passport, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.mlbom and res.mlbom is not None:
        Path(args.mlbom).write_text(json.dumps(res.mlbom, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.sarif:
        Path(args.sarif).write_text(json.dumps(res.to_sarif(), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"ModelSeal Passport SEALED -> {args.out}")
    print(f"  Verdict     : {res.decision.verdict.value} (policy={res.decision.policy_name})")
    print(f"  Merkle Root : {res.scan_report.inventory.bundle_merkle_root}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    pipe = ModelAdmissionPipeline(policy=args.policy)
    vres = pipe.verify(
        Path(args.target),
        Path(args.passport),
        public_key_path=args.public_key,
        enforce_policy_match=args.enforce_policy,
        max_age_hours=args.max_age_hours,
    )
    if args.json:
        sys.stdout.write(json.dumps(vres.to_dict(), indent=2, ensure_ascii=False) + "\n")
    else:
        status = "VERIFIED" if vres.valid else "REJECTED"
        print(f"ModelSeal Passport Verification: {status}")
        if vres.key_id:
            print(f"  Key ID      : {vres.key_id}")
        if vres.bundle_merkle_root:
            print(f"  Merkle Root : {vres.bundle_merkle_root}")
        for r in vres.reasons:
            print(f"  [FAIL] {r}")
    return 0 if vres.valid else 1


def _cmd_keygen(args: argparse.Namespace) -> int:
    kid, _ = generate_ed25519_keypair(args.private_key, args.public_key)
    print(f"Generated Ed25519 keypair (key_id={kid})")
    print(f"  Private key : {args.private_key}")
    print(f"  Public key  : {args.public_key}")
    return 0


def _cmd_mlbom(args: argparse.Namespace) -> int:
    pipe = _build_pipeline(args)
    res = pipe.evaluate(Path(args.target), include_mlbom=True)
    text = json.dumps(res.mlbom, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote CycloneDX 1.6 ML-BOM -> {args.out}")
    else:
        sys.stdout.write(text + "\n")
    return 0


def _cmd_init_policy(args: argparse.Namespace) -> int:
    pol = load_policy(args.preset)
    yml = dump_policy_yaml(pol)
    if args.out:
        Path(args.out).write_text(yml, encoding="utf-8")
        print(f"Wrote policy preset '{args.preset}' -> {args.out}")
    else:
        sys.stdout.write(yml)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="modelseal",
        description="ModelSeal — Zero-VRAM Pre-Deployment AI Model Security Scanner, Policy Gate, ML-BOM & Cryptographic Attestation Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_insp = sub.add_parser("inspect", help="Sniff formats, audit archives/shards, and compute streaming Merkle digests")
    p_insp.add_argument("target")
    p_insp.add_argument("--json", action="store_true")
    p_insp.add_argument("--no-hash", action="store_true")
    p_insp.add_argument("--max-files", type=int, default=5_000)
    p_insp.add_argument("--fail-on-findings", action="store_true")
    p_insp.set_defaults(func=_cmd_inspect)

    p_scan = sub.add_parser("scan", help="Run full pre-deployment static + policy (+ optional dynamic release) gate")
    p_scan.add_argument("target")
    p_scan.add_argument("--policy", default="enterprise-strict", help="Preset (dev|enterprise-strict|regulated-fsi) or policy.yaml path")
    p_scan.add_argument("--profile", choices=("fast", "release"), default="fast")
    p_scan.add_argument("--endpoint", default=None, help="Staging OpenAI-compatible URL for release drift probe")
    p_scan.add_argument("--model", default=None, help="Candidate model ID at --endpoint")
    p_scan.add_argument("--baseline-model", default=None, help="Optional baseline model ID for quantization drift comparison")
    p_scan.add_argument("--api-key", default="local")
    p_scan.add_argument("--sarif", default=None, help="Write SARIF 2.1.0 report to file")
    p_scan.add_argument("--mlbom", default=None, help="Write CycloneDX 1.6 ML-BOM JSON to file")
    p_scan.add_argument("--markdown", default=None, help="Write PR Markdown summary to file")
    p_scan.add_argument("--json", action="store_true")
    p_scan.add_argument("--no-hash", action="store_true")
    p_scan.add_argument("--max-files", type=int, default=5_000)
    p_scan.add_argument("--fail-on-findings", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_seal = sub.add_parser("seal", help="Scan, enforce policy, and emit an Ed25519 DSSE/in-toto Signed Model Passport")
    p_seal.add_argument("target")
    p_seal.add_argument("--private-key", required=True)
    p_seal.add_argument("--out", required=True, help="Output path for model_passport.intoto.json")
    p_seal.add_argument("--policy", default="enterprise-strict")
    p_seal.add_argument("--profile", choices=("fast", "release"), default="fast")
    p_seal.add_argument("--endpoint", default=None, help="Staging OpenAI-compatible URL for release drift probe")
    p_seal.add_argument("--model", default=None, help="Candidate model ID at --endpoint")
    p_seal.add_argument("--baseline-model", default=None, help="Optional baseline model ID for quantization drift comparison")
    p_seal.add_argument("--api-key", default="local")
    p_seal.add_argument("--mlbom", default=None)
    p_seal.add_argument("--sarif", default=None)
    p_seal.add_argument("--strict-pass-only", action="store_true")
    p_seal.set_defaults(func=_cmd_seal)

    p_ver = sub.add_parser("verify", help="Verify a Signed Model Passport against live weights before GPU mount")
    p_ver.add_argument("target")
    p_ver.add_argument("passport")
    p_ver.add_argument("--public-key", required=True)
    p_ver.add_argument("--policy", default="enterprise-strict")
    p_ver.add_argument("--enforce-policy", action="store_true", help="Require passport policy SHA-256 to match --policy")
    p_ver.add_argument("--max-age-hours", type=float, default=None)
    p_ver.add_argument("--json", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_kg = sub.add_parser("keygen", help="Generate Ed25519 signing keypair for ModelSeal passports")
    p_kg.add_argument("--private-key", required=True)
    p_kg.add_argument("--public-key", required=True)
    p_kg.set_defaults(func=_cmd_keygen)

    p_bom = sub.add_parser("mlbom", help="Generate CycloneDX 1.6 ML-BOM (modelCard) JSON for a model target")
    p_bom.add_argument("target")
    p_bom.add_argument("--policy", default="enterprise-strict")
    p_bom.add_argument("--out", default=None)
    p_bom.set_defaults(func=_cmd_mlbom)

    p_pol = sub.add_parser("init-policy", help="Export a starter policy.yaml from a built-in preset")
    p_pol.add_argument("--preset", choices=("dev", "enterprise-strict", "regulated-fsi"), default="enterprise-strict")
    p_pol.add_argument("--out", default=None)
    p_pol.set_defaults(func=_cmd_init_policy)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
