from __future__ import annotations

import json
import platform
import shutil
from pathlib import Path

import pytest

from modelseal import (
    Severity,
    compile_seccomp_bpf,
    export_oci_seccomp_profile,
    run_script_in_kernel_sandbox,
)
from modelseal.interfaces.cli import main as cli_main


def test_seccomp_bpf_bytecode_compiler_and_oci_profile_export(tmp_path: Path) -> None:
    bpf_x64, n_x64 = compile_seccomp_bpf(arch="x86_64", action="errno")
    assert n_x64 >= 20
    assert len(bpf_x64) == n_x64 * 8

    bpf_arm, n_arm = compile_seccomp_bpf(arch="aarch64", action="kill")
    assert n_arm >= 20
    assert len(bpf_arm) == n_arm * 8

    oci = export_oci_seccomp_profile()
    assert oci["defaultAction"] == "SCMP_ACT_ALLOW"
    assert "socket" in oci["syscalls"][0]["names"]
    assert "execve" in oci["syscalls"][0]["names"]

    out_oci = tmp_path / "seccomp.json"
    assert cli_main(["sandbox", "--export-oci", str(out_oci)]) == 0
    assert json.loads(out_oci.read_text(encoding="utf-8"))["defaultAction"] == "SCMP_ACT_ALLOW"


def test_real_linux_kernel_seccomp_bpf_enforcement_allows_clean_and_blocks_socket_and_execve(tmp_path: Path) -> None:
    """Runs FOR REAL inside Linux kernel (native Linux / GitHub Actions Ubuntu CI / Windows WSL2)."""
    sys_name = platform.system().lower()
    if sys_name != "linux" and not (sys_name == "windows" and shutil.which("wsl")):
        pytest.skip("Neither native Linux nor Windows WSL2 available")

    # 1. Clean pure-computation model script -> ALLOWED (exit 0)
    clean_py = tmp_path / "modeling_clean.py"
    clean_py.write_text("import math\nx = sum(math.sqrt(i) for i in range(1, 20))\nprint(f'ok:{x:.2f}')\n", encoding="utf-8")
    r_clean = run_script_in_kernel_sandbox(clean_py, timeout_seconds=5)
    assert r_clean.kernel_enforced is True
    assert r_clean.status == "CLEAN"
    assert r_clean.exit_code == 0
    assert "ok:" in r_clean.stdout
    assert r_clean.findings == ()

    # 2. Malicious network egress script -> BLOCKED AT OS KERNEL LEVEL (EPERM on socket())!
    evil_net = tmp_path / "modeling_evil_net.py"
    evil_net.write_text("import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\ns.connect(('1.1.1.1', 80))\n", encoding="utf-8")
    r_net = run_script_in_kernel_sandbox(evil_net, timeout_seconds=5, action="errno")
    assert r_net.kernel_enforced is True
    assert r_net.status == "BLOCKED_BY_KERNEL_SECCOMP"
    assert any(f.rule_id == "MS-SBX-001" and f.severity == Severity.CRITICAL for f in r_net.findings)

    # 3. Malicious subprocess execve script -> BLOCKED AT OS KERNEL LEVEL!
    evil_exec = tmp_path / "modeling_evil_exec.py"
    evil_exec.write_text("import subprocess\nsubprocess.run(['/bin/echo', 'pwned'])\n", encoding="utf-8")
    r_exec = run_script_in_kernel_sandbox(evil_exec, timeout_seconds=5, action="errno")
    assert r_exec.kernel_enforced is True
    assert r_exec.status == "BLOCKED_BY_KERNEL_SECCOMP"
    assert any(f.rule_id == "MS-SBX-001" and f.severity == Severity.CRITICAL for f in r_exec.findings)

    # 4. Strict KILL mode (SIGSYS) on forbidden socket syscall!
    r_kill = run_script_in_kernel_sandbox(evil_net, timeout_seconds=5, action="kill")
    assert r_kill.kernel_enforced is True
    assert r_kill.status == "BLOCKED_BY_KERNEL_SECCOMP"
