from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from modelseal.core.magic_sniffer import MAX_SAFETENSORS_HEADER_BYTES
from modelseal.domain.models import ArtifactDescriptor, Finding, ModelFormat, Severity

_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "F64": 8, "I64": 8, "U64": 8,
}


def _analyze_float_bytes(dtype: str, raw: bytes) -> tuple[int, int, int, int]:
    """Pure-Python IEEE-754 streaming stats: (nan_count, inf_count, extreme_magnitude_count, total_vals)."""
    nans = 0
    infs = 0
    extremes = 0
    total = 0
    if dtype == "F32":
        n = len(raw) // 4
        total = n
        for (val,) in struct.iter_unpack("<f", raw[: n * 4]):
            if math.isnan(val):
                nans += 1
            elif math.isinf(val):
                infs += 1
            elif abs(val) > 1e5:
                extremes += 1
    elif dtype == "F64":
        n = len(raw) // 8
        total = n
        for (val,) in struct.iter_unpack("<d", raw[: n * 8]):
            if math.isnan(val):
                nans += 1
            elif math.isinf(val):
                infs += 1
            elif abs(val) > 1e5:
                extremes += 1
    elif dtype == "F16":
        n = len(raw) // 2
        total = n
        for (bits,) in struct.iter_unpack("<H", raw[: n * 2]):
            exp = (bits >> 10) & 0x1F
            mant = bits & 0x03FF
            if exp == 0x1F:
                if mant != 0:
                    nans += 1
                else:
                    infs += 1
    elif dtype == "BF16":
        n = len(raw) // 2
        total = n
        for (bits,) in struct.iter_unpack("<H", raw[: n * 2]):
            exp = (bits >> 7) & 0xFF
            mant = bits & 0x7F
            if exp == 0xFF:
                if mant != 0:
                    nans += 1
                else:
                    infs += 1
    return nans, infs, extremes, total


class SafeTensorsAndLoRAScanner:
    """Zero-VRAM O(1)-RAM streaming auditor for SafeTensors shards (500 KB to 405B) and LoRA adapters."""

    supported_formats: frozenset[ModelFormat] = frozenset({
        ModelFormat.SAFETENSORS,
        ModelFormat.LORA_ADAPTER_CONFIG,
    })

    def __init__(self, *, sample_window_bytes: int = 8192, max_sampled_tensors: int = 64) -> None:
        self.sample_window_bytes = sample_window_bytes
        self.max_sampled_tensors = max_sampled_tensors

    def scan(self, artifact: ArtifactDescriptor) -> list[Finding]:
        if artifact.sniff.detected_format == ModelFormat.LORA_ADAPTER_CONFIG:
            return self._scan_lora_config(artifact.absolute_path)
        return self._scan_safetensors(artifact.absolute_path)

    def _scan_safetensors(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        file_size = path.stat().st_size
        if file_size < 10:
            findings.append(
                Finding(
                    rule_id="MS-ST-001",
                    title="Truncated SafeTensors File",
                    severity=Severity.HIGH,
                    category="serialization",
                    file_path=str(path),
                    message=f"SafeTensors file size ({file_size} bytes) is smaller than minimal header.",
                )
            )
            return findings

        with path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            if hdr_len > MAX_SAFETENSORS_HEADER_BYTES or (8 + hdr_len) > file_size:
                findings.append(
                    Finding(
                        rule_id="MS-ST-001",
                        title="SafeTensors Header Size Bomb or Out-of-Bounds Length",
                        severity=Severity.CRITICAL,
                        category="dos_limit",
                        file_path=str(path),
                        message=f"Declared header length {hdr_len} bytes exceeds safe limit or file size ({file_size}).",
                        evidence={"header_len": hdr_len, "file_size": file_size},
                    )
                )
                return findings

            raw_hdr = fh.read(hdr_len)
            try:
                header = json.loads(raw_hdr.decode("utf-8"))
            except Exception as exc:
                findings.append(
                    Finding(
                        rule_id="MS-ST-001",
                        title="Invalid JSON in SafeTensors Header",
                        severity=Severity.HIGH,
                        category="serialization",
                        file_path=str(path),
                        message=f"Failed to parse SafeTensors JSON header: {exc}",
                    )
                )
                return findings

            if not isinstance(header, dict):
                return findings

            data_base = 8 + hdr_len
            payload_size = file_size - data_base
            intervals: list[tuple[int, int, str]] = []
            sampled_count = 0
            nan_tensors: list[str] = []
            inf_tensors: list[str] = []
            extreme_tensors: list[str] = []
            lora_a_keys: set[str] = set()
            lora_b_keys: set[str] = set()

            for tname, meta in header.items():
                if tname == "__metadata__":
                    if isinstance(meta, dict):
                        meta_str = json.dumps(meta, ensure_ascii=False)
                        if any(tok in meta_str for tok in ("__subclasses__", "__globals__", "__builtins__", "os.system")):
                            findings.append(
                                Finding(
                                    rule_id="MS-ST-004",
                                    title="Suspicious Code/SSTI Payload in SafeTensors __metadata__",
                                    severity=Severity.HIGH,
                                    category="template_ssti",
                                    file_path=str(path),
                                    message="SafeTensors __metadata__ contains Python introspection or command tokens.",
                                )
                            )
                    continue

                if not isinstance(meta, dict):
                    continue
                dtype = str(meta.get("dtype", ""))
                shape = meta.get("shape")
                offsets = meta.get("data_offsets")

                if dtype not in _DTYPE_BYTES or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
                    findings.append(
                        Finding(
                            rule_id="MS-ST-002",
                            title="Malformed Tensor Descriptor in SafeTensors Header",
                            severity=Severity.HIGH,
                            category="serialization",
                            file_path=str(path),
                            message=f"Tensor '{tname}' has invalid dtype/shape/data_offsets metadata.",
                            evidence={"tensor": tname, "dtype": dtype},
                        )
                    )
                    continue

                start_off, end_off = int(offsets[0]), int(offsets[1])
                if start_off < 0 or end_off < start_off or end_off > payload_size:
                    findings.append(
                        Finding(
                            rule_id="MS-ST-002",
                            title="SafeTensors Tensor Byte Offset Out of Bounds",
                            severity=Severity.CRITICAL,
                            category="serialization",
                            file_path=str(path),
                            message=(
                                f"Tensor '{tname}' offsets [{start_off}, {end_off}) exceed payload bounds "
                                f"[0, {payload_size})."
                            ),
                            evidence={"tensor": tname, "offsets": [start_off, end_off], "payload_size": payload_size},
                        )
                    )
                    continue

                # Check shape * dtype_size == byte_length
                numel = 1
                bad_dim = False
                for d in shape:
                    if not isinstance(d, int) or d < 0:
                        bad_dim = True
                        break
                    numel *= d
                expected_bytes = numel * _DTYPE_BYTES[dtype]
                actual_bytes = end_off - start_off
                if bad_dim or expected_bytes != actual_bytes:
                    findings.append(
                        Finding(
                            rule_id="MS-ST-002",
                            title="SafeTensors Tensor Shape vs Byte-Length Mismatch",
                            severity=Severity.HIGH,
                            category="serialization",
                            file_path=str(path),
                            message=(
                                f"Tensor '{tname}' shape {shape} ({dtype}) requires {expected_bytes} bytes, "
                                f"but offsets span {actual_bytes} bytes."
                            ),
                            evidence={"tensor": tname, "expected_bytes": expected_bytes, "actual_bytes": actual_bytes},
                        )
                    )

                intervals.append((start_off, end_off, tname))

                # Track LoRA A/B pairing
                if ".lora_a." in tname.lower():
                    lora_a_keys.add(tname.lower().replace(".lora_a.", ".lora_x."))
                elif ".lora_b." in tname.lower():
                    lora_b_keys.add(tname.lower().replace(".lora_b.", ".lora_x."))

                # Streaming O(1)-RAM NaN/Inf/Extreme-Magnitude sample check for float tensors
                if dtype in {"F32", "F64", "F16", "BF16"} and actual_bytes > 0 and sampled_count < self.max_sampled_tensors:
                    sampled_count += 1
                    fh.seek(data_base + start_off)
                    sample = fh.read(min(actual_bytes, self.sample_window_bytes))
                    n_nan, n_inf, n_ext, _ = _analyze_float_bytes(dtype, sample)
                    if n_nan > 0:
                        nan_tensors.append(tname)
                    if n_inf > 0:
                        inf_tensors.append(tname)
                    if n_ext > 0:
                        extreme_tensors.append(tname)

            # Check overlapping tensor byte intervals (aliasing / smuggling)
            intervals.sort(key=lambda x: (x[0], x[1]))
            for i in range(1, len(intervals)):
                prev_s, prev_e, prev_name = intervals[i - 1]
                cur_s, cur_e, cur_name = intervals[i]
                if cur_s < prev_e and cur_e > cur_s:
                    findings.append(
                        Finding(
                            rule_id="MS-ST-002",
                            title="Overlapping Tensor Byte Offsets in SafeTensors",
                            severity=Severity.CRITICAL,
                            category="serialization",
                            file_path=str(path),
                            message=(
                                f"Tensors '{prev_name}' [{prev_s},{prev_e}) and '{cur_name}' [{cur_s},{cur_e}) "
                                "overlap in payload memory."
                            ),
                            evidence={"tensor_a": prev_name, "tensor_b": cur_name},
                        )
                    )
                    break

            if nan_tensors or inf_tensors:
                findings.append(
                    Finding(
                        rule_id="MS-ST-003",
                        title="Corrupted / Non-Finite (NaN/Inf) Tensor Weights Detected",
                        severity=Severity.HIGH,
                        category="weight_integrity",
                        file_path=str(path),
                        message=(
                            f"Streaming weight audit detected NaN in {len(nan_tensors)} tensor(s) and "
                            f"Inf in {len(inf_tensors)} tensor(s) (sample: {(nan_tensors + inf_tensors)[:4]})."
                        ),
                        remediation="Re-export or re-quantize checkpoint; non-finite weights cause NaN collapse in production VRAM.",
                        evidence={"nan_tensors": nan_tensors[:10], "inf_tensors": inf_tensors[:10]},
                    )
                )

            if extreme_tensors:
                findings.append(
                    Finding(
                        rule_id="MS-ST-005",
                        title="Extreme-Magnitude Weight Outliers Detected (> 1e5)",
                        severity=Severity.MEDIUM,
                        category="weight_integrity",
                        file_path=str(path),
                        message=(
                            f"Streaming audit detected extreme weight values (> 1e5) in {len(extreme_tensors)} tensor(s) "
                            f"(sample: {extreme_tensors[:4]}), indicating weight tampering or quantization instability."
                        ),
                        mitre_atlas=("AML.T0018",),
                        evidence={"extreme_tensors": extreme_tensors[:10]},
                    )
                )

            if (lora_a_keys or lora_b_keys) and lora_a_keys != lora_b_keys:
                unmatched = sorted(lora_a_keys ^ lora_b_keys)
                findings.append(
                    Finding(
                        rule_id="MS-LORA-002",
                        title="Unpaired LoRA A/B Adapter Matrices Detected",
                        severity=Severity.MEDIUM,
                        category="weight_integrity",
                        file_path=str(path),
                        message=f"Found {len(unmatched)} unpaired LoRA A/B matrix keys in adapter weights.",
                        evidence={"unmatched_sample": unmatched[:5]},
                    )
                )

        return findings

    def _scan_lora_config(self, path: Path) -> list[Finding]:
        findings: list[Finding] = []
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return findings
        if not isinstance(cfg, dict):
            return findings

        r = cfg.get("r")
        alpha = cfg.get("lora_alpha")
        if isinstance(r, (int, float)) and isinstance(alpha, (int, float)) and r > 0:
            scale = float(alpha) / float(r)
            if scale > 16.0:
                findings.append(
                    Finding(
                        rule_id="MS-LORA-001",
                        title="Extreme LoRA Scaling Ratio (Potential Sleeper/Backdoor Amplification)",
                        severity=Severity.MEDIUM,
                        category="weight_integrity",
                        file_path=str(path),
                        message=f"LoRA adapter declares lora_alpha/r = {scale:.1f}x (alpha={alpha}, r={r}), far above typical [0.5x..4x].",
                        mitre_atlas=("AML.T0018",),
                        evidence={"r": r, "lora_alpha": alpha, "scale": round(scale, 2)},
                    )
                )
        if not cfg.get("base_model_name_or_path"):
            findings.append(
                Finding(
                    rule_id="MS-LORA-003",
                    title="LoRA Adapter Missing Base Model Provenance",
                    severity=Severity.LOW,
                    category="bundle_integrity",
                    file_path=str(path),
                    message="adapter_config.json omits 'base_model_name_or_path', breaking adapter lineage tracking.",
                )
            )
        return findings
