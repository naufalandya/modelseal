from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from modelseal.core.bundle_walker import BundleWalkConfig, ModelBundleWalker
from modelseal.policy.dynamic_probe import DynamicSafetyReport
from modelseal.policy.engine import GateVerdict, PolicyDecision
from modelseal.scanners.registry import ScanReport

IN_TOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
MODELSEAL_PREDICATE_TYPE = "https://modelseal.dev/attestation/v1"
DSSE_PAYLOAD_TYPE = "application/vnd.in-toto+json"


def _dsse_pae(payload_type: str, payload: bytes) -> bytes:
    """Standard DSSE v1 Pre-Authentication Encoding (PAE) preventing payload-type confusion attacks."""
    pt_b = payload_type.encode("utf-8")
    return b"DSSEv1 " + str(len(pt_b)).encode("ascii") + b" " + pt_b + b" " + str(len(payload)).encode("ascii") + b" " + payload


def generate_ed25519_keypair(private_key_path: Path | str, public_key_path: Path | str) -> tuple[str, str]:
    """Generate an Ed25519 signing keypair in PEM format and return (key_id, public_pem)."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()

    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    Path(private_key_path).parent.mkdir(parents=True, exist_ok=True)
    Path(public_key_path).parent.mkdir(parents=True, exist_ok=True)
    Path(private_key_path).write_bytes(priv_pem)
    Path(public_key_path).write_bytes(pub_pem)
    key_id = hashlib.sha256(pub_pem).hexdigest()[:16]
    return key_id, pub_pem.decode("utf-8")


def _load_private_key(path: Path | str) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(Path(path).read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError("Private key must be an Ed25519 key")
    return key


def _load_public_key(path: Path | str) -> tuple[Ed25519PublicKey, str]:
    raw = Path(path).read_bytes()
    key = serialization.load_pem_public_key(raw)
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("Public key must be an Ed25519 key")
    return key, hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class PassportVerificationResult:
    valid: bool
    reasons: tuple[str, ...]
    key_id: str | None = None
    verdict: str | None = None
    policy_name: str | None = None
    policy_sha256: str | None = None
    bundle_merkle_root: str | None = None
    sealed_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reasons": list(self.reasons),
            "key_id": self.key_id,
            "verdict": self.verdict,
            "policy_name": self.policy_name,
            "policy_sha256": self.policy_sha256,
            "bundle_merkle_root": self.bundle_merkle_root,
            "sealed_at_utc": self.sealed_at_utc,
        }


def seal_model_passport(
    report: ScanReport,
    decision: PolicyDecision,
    *,
    private_key_path: Path | str,
    mlbom: dict[str, Any] | None = None,
    dynamic_report: DynamicSafetyReport | None = None,
    allow_warn: bool = True,
) -> dict[str, Any]:
    """Create an Ed25519-signed DSSE + in-toto v1 Model Passport binding weights, Merkle root, and policy verdict.

    Refuses to seal models whose policy decision is BLOCK (or WARN when allow_warn=False).
    """
    if decision.verdict == GateVerdict.BLOCK:
        raise ValueError(
            f"Refusing to seal BLOCKED model under policy '{decision.policy_name}': "
            + "; ".join(decision.blocking_reasons[:3])
        )
    if decision.verdict == GateVerdict.WARN and not allow_warn:
        raise ValueError(f"Refusing to seal WARN model with allow_warn=False under policy '{decision.policy_name}'")
    if not report.inventory.bundle_merkle_root:
        raise ValueError("Cannot seal passport without computed bundle_merkle_root (disable --no-hash)")

    priv = _load_private_key(private_key_path)
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    key_id = hashlib.sha256(pub_pem).hexdigest()[:16]

    subjects: list[dict[str, Any]] = [
        {
            "name": Path(report.inventory.root_path).name,
            "digest": {
                "merkle_sha256": report.inventory.bundle_merkle_root,
            },
        }
    ]
    for art in report.inventory.artifacts:
        if art.digest:
            subjects.append(
                {
                    "name": art.relative_path,
                    "digest": {
                        "sha256": art.digest.sha256,
                        "merkle_sha256": art.digest.merkle_root,
                    },
                    "size_bytes": art.size_bytes,
                }
            )

    mlbom_sha = (
        hashlib.sha256(json.dumps(mlbom, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if mlbom is not None
        else None
    )

    statement: dict[str, Any] = {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": subjects,
        "predicateType": MODELSEAL_PREDICATE_TYPE,
        "predicate": {
            "tool": {"name": "modelseal", "version": "0.1.0"},
            "sealed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bundle_kind": report.inventory.bundle_kind.value,
            "total_files": report.inventory.total_files,
            "total_bytes": report.inventory.total_bytes,
            "policy_name": decision.policy_name,
            "policy_sha256": decision.policy_sha256,
            "verdict": decision.verdict.value,
            "severity_counts": report.counts_by_severity(),
            "scanners_executed": list(report.scanners_executed),
            "mlbom_sha256": mlbom_sha,
            "dynamic_safety": dynamic_report.to_dict() if dynamic_report else None,
        },
    }

    payload_bytes = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pae = _dsse_pae(DSSE_PAYLOAD_TYPE, payload_bytes)
    sig = priv.sign(pae)

    return {
        "payloadType": DSSE_PAYLOAD_TYPE,
        "payload": base64.b64encode(payload_bytes).decode("ascii"),
        "signatures": [
            {
                "keyid": key_id,
                "sig": base64.b64encode(sig).decode("ascii"),
            }
        ],
    }


def verify_model_passport(
    target_path: Path | str,
    passport_path: Path | str,
    *,
    public_key_path: Path | str,
    expected_policy_sha256: str | None = None,
    max_age_hours: float | None = None,
) -> PassportVerificationResult:
    """Cryptographically verify a DSSE/in-toto Model Passport against live model artifacts on disk before GPU mount."""
    reasons: list[str] = []
    try:
        envelope = json.loads(Path(passport_path).read_text(encoding="utf-8"))
        payload_type = str(envelope["payloadType"])
        payload_bytes = base64.b64decode(envelope["payload"])
        sigs = envelope.get("signatures") or []
    except Exception as exc:
        return PassportVerificationResult(False, (f"Malformed DSSE passport envelope: {exc}",))

    if payload_type != DSSE_PAYLOAD_TYPE:
        return PassportVerificationResult(False, (f"Unexpected DSSE payloadType '{payload_type}'",))
    if not sigs:
        return PassportVerificationResult(False, ("Passport contains no signatures",))

    pub, pub_key_id = _load_public_key(public_key_path)
    pae = _dsse_pae(payload_type, payload_bytes)

    sig_valid = False
    matched_kid: str | None = None
    for s in sigs:
        try:
            raw_sig = base64.b64decode(s["sig"])
            pub.verify(raw_sig, pae)
            sig_valid = True
            matched_kid = str(s.get("keyid") or pub_key_id)
            break
        except (InvalidSignature, KeyError, ValueError):
            continue

    if not sig_valid:
        return PassportVerificationResult(False, ("Ed25519 cryptographic signature verification FAILED",))

    try:
        statement = json.loads(payload_bytes.decode("utf-8"))
        if statement.get("_type") != IN_TOTO_STATEMENT_TYPE:
            return PassportVerificationResult(False, ("Unsupported in-toto statement type",))
        pred = statement["predicate"]
        subjects = statement["subject"]
    except Exception as exc:
        return PassportVerificationResult(False, (f"Malformed in-toto statement payload: {exc}",))

    verdict = str(pred.get("verdict", ""))
    policy_name = str(pred.get("policy_name", ""))
    policy_sha = str(pred.get("policy_sha256", ""))
    sealed_at = str(pred.get("sealed_at_utc", ""))

    if verdict == GateVerdict.BLOCK.value or verdict not in {GateVerdict.PASS.value, GateVerdict.WARN.value}:
        reasons.append(f"Attested verdict '{verdict}' is not eligible for production mount")

    if expected_policy_sha256 and policy_sha != expected_policy_sha256:
        reasons.append(
            f"Policy digest mismatch (passport={policy_sha[:12]}..., expected={expected_policy_sha256[:12]}...)"
        )

    if max_age_hours is not None and sealed_at:
        try:
            dt = datetime.strptime(sealed_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
            if age_h > max_age_hours:
                reasons.append(f"Passport expired ({age_h:.1f}h old > max_age_hours={max_age_hours})")
        except ValueError:
            reasons.append("Invalid sealed_at_utc timestamp in passport")

    # Re-walk target on disk (O(1) RAM streaming Merkle SHA-256) and verify exact integrity!
    expected_merkle = str(subjects[0].get("digest", {}).get("merkle_sha256", "")) if subjects else ""
    expected_files = {
        str(s["name"]): str(s.get("digest", {}).get("sha256", ""))
        for s in subjects[1:]
        if isinstance(s, dict) and "name" in s
    }

    walker = ModelBundleWalker(config=BundleWalkConfig(compute_hashes=True, inspect_archives=False))
    try:
        live_inv = walker.walk(target_path)
    except FileNotFoundError as exc:
        return PassportVerificationResult(False, (str(exc),), matched_kid, verdict, policy_name, policy_sha, expected_merkle, sealed_at)

    if live_inv.bundle_merkle_root != expected_merkle:
        reasons.append(
            f"Bundle Merkle root mismatch! Live weights tampered or modified "
            f"(live={str(live_inv.bundle_merkle_root)[:12]}..., attested={expected_merkle[:12]}...)"
        )

    live_files = {a.relative_path: (a.digest.sha256 if a.digest else "") for a in live_inv.artifacts}
    for rel, exp_sha in expected_files.items():
        if rel not in live_files:
            reasons.append(f"Missing attested artifact on disk: '{rel}'")
        elif live_files[rel] != exp_sha:
            reasons.append(f"SHA-256 tamper detected in '{rel}'")
    for rel in live_files:
        if rel not in expected_files:
            reasons.append(f"Unexpected unattested file added to model directory: '{rel}'")

    return PassportVerificationResult(
        valid=(len(reasons) == 0),
        reasons=tuple(reasons),
        key_id=matched_kid,
        verdict=verdict,
        policy_name=policy_name,
        policy_sha256=policy_sha,
        bundle_merkle_root=expected_merkle,
        sealed_at_utc=sealed_at,
    )
