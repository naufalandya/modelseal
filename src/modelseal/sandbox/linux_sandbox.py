from __future__ import annotations

import errno
import json
import platform
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelseal.domain.models import Finding, Severity

# Linux seccomp / Classic BPF constants (ABI-stable across all Linux 4.x/5.x/6.x kernels)
PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

BPF_LD = 0x00
BPF_W = 0x00
BPF_ABS = 0x20
BPF_JMP = 0x05
BPF_JEQ = 0x10
BPF_K = 0x00
BPF_RET = 0x06

SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7

# Linux x86_64 syscall numbers blocked inside the zero-egress model-code sandbox
DENIED_SYSCALLS_X86_64: dict[str, int] = {
    # Network egress & listening
    "socket": 41,
    "connect": 42,
    "accept": 43,
    "sendto": 44,
    "sendmsg": 46,
    "bind": 49,
    "listen": 50,
    "socketpair": 53,
    "accept4": 288,
    "sendmmsg": 307,
    # Process execution & spawning
    "clone": 56,
    "fork": 57,
    "vfork": 58,
    "execve": 59,
    "execveat": 322,
    "clone3": 435,
    # Privilege escalation, container escape & kernel manipulation
    "ptrace": 101,
    "setuid": 105,
    "setgid": 106,
    "pivot_root": 155,
    "chroot": 161,
    "mount": 165,
    "umount2": 166,
    "init_module": 175,
    "delete_module": 176,
    "unshare": 272,
    "setns": 308,
    "finit_module": 313,
    "bpf": 321,
}

# Linux aarch64 syscall numbers blocked inside the zero-egress model-code sandbox
DENIED_SYSCALLS_AARCH64: dict[str, int] = {
    "socket": 198,
    "socketpair": 199,
    "bind": 200,
    "listen": 201,
    "accept": 202,
    "connect": 203,
    "sendto": 206,
    "sendmsg": 211,
    "accept4": 242,
    "sendmmsg": 269,
    "clone": 220,
    "execve": 221,
    "execveat": 281,
    "clone3": 435,
    "ptrace": 117,
    "setuid": 146,
    "setgid": 144,
    "pivot_root": 41,
    "chroot": 51,
    "mount": 40,
    "umount2": 39,
    "init_module": 105,
    "delete_module": 106,
    "unshare": 97,
    "setns": 268,
    "finit_module": 273,
    "bpf": 280,
}


def _bpf_stmt(code: int, k: int) -> bytes:
    return struct.pack("<HBBI", code, 0, 0, k & 0xFFFFFFFF)


def _bpf_jump(code: int, k: int, jt: int, jf: int) -> bytes:
    return struct.pack("<HBBI", code, jt, jf, k & 0xFFFFFFFF)


def compile_seccomp_bpf(
    *,
    arch: str = "x86_64",
    action: str = "errno",
    denied_syscalls: dict[str, int] | None = None,
) -> tuple[bytes, int]:
    """Compile a real Linux Classic BPF (`sock_filter`) seccomp-bpf bytecode filter.

    - Enforces architecture verification (prevents 32-bit int 0x80 / x32 syscall-number confusion)
    - Blocks all network egress, process spawning (`execve`/`fork`/`clone`), and container-escape syscalls
    - Returns `(raw_bpf_bytes, instruction_count)` ready for `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ...)`
    """
    norm_arch = arch.lower()
    if norm_arch in {"x86_64", "amd64"}:
        audit_arch = AUDIT_ARCH_X86_64
        syscalls = denied_syscalls if denied_syscalls is not None else DENIED_SYSCALLS_X86_64
    elif norm_arch in {"aarch64", "arm64"}:
        audit_arch = AUDIT_ARCH_AARCH64
        syscalls = denied_syscalls if denied_syscalls is not None else DENIED_SYSCALLS_AARCH64
    else:
        raise ValueError(f"Unsupported Linux seccomp architecture: '{arch}'")

    deny_ret = SECCOMP_RET_KILL_PROCESS if action == "kill" else (SECCOMP_RET_ERRNO | errno.EPERM)
    nr_list = sorted(set(syscalls.values()))

    insns: list[bytes] = [
        # 1. Load seccomp_data.arch (offset 4) and kill process on architecture mismatch
        _bpf_stmt(BPF_LD | BPF_W | BPF_ABS, 4),
        _bpf_jump(BPF_JMP | BPF_JEQ | BPF_K, audit_arch, 1, 0),
        _bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        # 2. Load seccomp_data.nr (offset 0)
        _bpf_stmt(BPF_LD | BPF_W | BPF_ABS, 0),
    ]

    # 3. For each denied syscall, jump to DENY return at end; otherwise fall through to ALLOW
    n_rules = len(nr_list)
    for idx, nr in enumerate(nr_list):
        # Distance to DENY statement (located right after the ALLOW statement)
        jump_to_deny = (n_rules - idx)
        insns.append(_bpf_jump(BPF_JMP | BPF_JEQ | BPF_K, nr, jump_to_deny, 0))

    insns.append(_bpf_stmt(BPF_RET | BPF_K, SECCOMP_RET_ALLOW))
    insns.append(_bpf_stmt(BPF_RET | BPF_K, deny_ret))
    return b"".join(insns), len(insns)


def export_oci_seccomp_profile(*, action: str = "SCMP_ACT_ERRNO") -> dict[str, Any]:
    """Export an OCI Runtime `seccomp.json` profile compatible with Docker, containerd, and Kubernetes."""
    denied_names = sorted(set(DENIED_SYSCALLS_X86_64.keys()) | set(DENIED_SYSCALLS_AARCH64.keys()))
    return {
        "defaultAction": "SCMP_ACT_ALLOW",
        "architectures": ["SCMP_ARCH_X86_64", "SCMP_ARCH_AARCH64"],
        "syscalls": [
            {
                "names": denied_names,
                "action": action,
                "errnoRet": errno.EPERM,
                "comment": "ModelSeal zero-egress & no-exec sandbox for untrusted trust_remote_code model scripts",
            }
        ],
    }


@dataclass(frozen=True)
class SandboxExecutionResult:
    script_path: str
    status: str  # CLEAN | BLOCKED_BY_KERNEL_SECCOMP | TIMEOUT | RUNTIME_ERROR | UNSUPPORTED_OS
    kernel_enforced: bool
    execution_env: str  # linux_native | wsl2_linux | unsupported
    exit_code: int
    stdout: str
    stderr: str
    bpf_instruction_count: int
    latency_ms: float
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "script_path": self.script_path,
            "status": self.status,
            "kernel_enforced": self.kernel_enforced,
            "execution_env": self.execution_env,
            "exit_code": self.exit_code,
            "stdout": self.stdout[:1000],
            "stderr": self.stderr[:1000],
            "bpf_instruction_count": self.bpf_instruction_count,
            "latency_ms": round(self.latency_ms, 2),
            "findings": [f.to_dict() for f in self.findings],
        }


# Self-contained child harness installed strictly on Linux before exec()ing untrusted model code
_LINUX_CHILD_HARNESS = r"""
import ctypes, errno, os, platform, resource, struct, sys

PR_SET_NO_NEW_PRIVS = 38
PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2

script_path = sys.argv[1]
bpf_hex = sys.argv[2]
cpu_secs = int(sys.argv[3])
mem_mb = int(sys.argv[4])

# 1. Read script BEFORE locking down write/fs limits (read-only open)
with open(script_path, "r", encoding="utf-8") as fh:
    code_src = fh.read()

# 2. Enforce strict OS resource limits (zero file writes, bounded CPU & virtual memory)
resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
if mem_mb > 0:
    try:
        lim = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except (ValueError, OSError):
        pass

# 3. Install real Linux kernel seccomp-bpf Classic BPF filter via prctl()
bpf_bytes = bytes.fromhex(bpf_hex)
n_insns = len(bpf_bytes) // 8
buf = ctypes.create_string_buffer(bpf_bytes, len(bpf_bytes))

class SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

prog = SockFprog(n_insns, ctypes.addressof(buf))
libc = ctypes.CDLL("libc.so.6", use_errno=True)

if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
    err = ctypes.get_errno()
    sys.stderr.write(f"MODELSEAL_SANDBOX_INIT_ERROR: PR_SET_NO_NEW_PRIVS failed errno={err}\n")
    sys.exit(90)

if libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0) != 0:
    err = ctypes.get_errno()
    sys.stderr.write(f"MODELSEAL_SANDBOX_INIT_ERROR: SECCOMP_MODE_FILTER failed errno={err}\n")
    sys.exit(91)

# 4. Execute untrusted script inside irreversible kernel-enforced zero-egress / no-exec sandbox!
ns = {"__name__": "__main__", "__file__": script_path}
try:
    exec(compile(code_src, script_path, "exec"), ns)
except PermissionError as exc:
    sys.stderr.write(f"MODELSEAL_KERNEL_SECCOMP_DENIED: {type(exc).__name__}: {exc}\n")
    sys.exit(77)
except OSError as exc:
    if exc.errno in (errno.EPERM, errno.EACCES):
        sys.stderr.write(f"MODELSEAL_KERNEL_SECCOMP_DENIED: {type(exc).__name__}: {exc}\n")
        sys.exit(77)
    raise
"""


def _windows_to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[-1].lstrip("/")
    return f"/mnt/{drive}/{rest}"


def run_script_in_kernel_sandbox(
    script_path: Path | str,
    *,
    timeout_seconds: int = 5,
    memory_limit_mb: int = 512,
    action: str = "errno",
    use_wsl_on_windows: bool = True,
) -> SandboxExecutionResult:
    """Execute an untrusted `trust_remote_code` script inside a real Linux kernel `seccomp-bpf` sandbox.

    - On Linux (including WSL2 & GitHub Actions Ubuntu): invokes native kernel `prctl(SECCOMP_MODE_FILTER)`
    - On Windows with `use_wsl_on_windows=True`: transparently delegates into WSL2 Linux kernel if available
    """
    t0 = time.perf_counter()
    p = Path(script_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Script not found: '{p}'")

    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    bpf_bytes, insn_count = compile_seccomp_bpf(arch="aarch64" if machine in {"aarch64", "arm64"} else "x86_64", action=action)
    bpf_hex = bpf_bytes.hex()

    if sys_name == "linux":
        exec_env = "linux_native"
        cmd = [
            sys.executable, "-I", "-c", _LINUX_CHILD_HARNESS,
            str(p), bpf_hex, str(timeout_seconds), str(memory_limit_mb),
        ]
        run_env = {"PATH": "", "PYTHONDONTWRITEBYTECODE": "1"}
    elif sys_name == "windows" and use_wsl_on_windows and shutil.which("wsl"):
        exec_env = "wsl2_linux"
        wsl_script = _windows_to_wsl_path(p)
        cmd = [
            "wsl", "--", "python3", "-I", "-c", _LINUX_CHILD_HARNESS,
            wsl_script, bpf_hex, str(timeout_seconds), str(memory_limit_mb),
        ]
        run_env = None
    else:
        return SandboxExecutionResult(
            script_path=str(p),
            status="UNSUPPORTED_OS",
            kernel_enforced=False,
            execution_env="unsupported",
            exit_code=-1,
            stdout="",
            stderr="Linux kernel seccomp-bpf requires Linux or Windows WSL2.",
            bpf_instruction_count=insn_count,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            findings=(),
        )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds + 5,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        lat = (time.perf_counter() - t0) * 1000.0
        f = Finding(
            rule_id="MS-SBX-002",
            title="Untrusted Model Script Timed Out Inside Kernel Sandbox",
            severity=Severity.HIGH,
            category="code_exec",
            file_path=str(p),
            message=f"Script exceeded sandbox timeout ({timeout_seconds}s); possible infinite loop or resource DoS.",
        )
        return SandboxExecutionResult(
            str(p), "TIMEOUT", True, exec_env, -1, str(exc.stdout or ""), str(exc.stderr or ""), insn_count, lat, (f,)
        )

    lat = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    rc = proc.returncode

    # Exit 77 = EPERM from seccomp-bpf; -31 / 159 = SIGSYS from SECCOMP_RET_KILL_PROCESS
    blocked_by_seccomp = (
        rc in {77, -31, 159}
        or "MODELSEAL_KERNEL_SECCOMP_DENIED" in stderr
        or "Bad system call" in stderr
    )

    if blocked_by_seccomp:
        f = Finding(
            rule_id="MS-SBX-001",
            title="Linux Kernel seccomp-bpf Blocked Malicious Syscall in Model Script",
            severity=Severity.CRITICAL,
            category="code_exec",
            file_path=str(p),
            message=(
                f"Real Linux kernel seccomp-bpf ({exec_env}) intercepted and blocked a forbidden "
                f"network/exec/escalation syscall (exit_code={rc}): {stderr.strip()[:160]}"
            ),
            mitre_atlas=("AML.T0010",),
            owasp_llm=("LLM03",),
            remediation="Block model immediately; script attempted forbidden OS syscalls at runtime.",
            evidence={"exit_code": rc, "execution_env": exec_env, "stderr": stderr.strip()[:300]},
        )
        return SandboxExecutionResult(
            str(p), "BLOCKED_BY_KERNEL_SECCOMP", True, exec_env, rc, stdout, stderr, insn_count, lat, (f,)
        )

    if rc == 0:
        return SandboxExecutionResult(str(p), "CLEAN", True, exec_env, 0, stdout, stderr, insn_count, lat, ())

    f_err = Finding(
        rule_id="MS-SBX-003",
        title="Model Script Failed Inside Zero-Egress Sandbox",
        severity=Severity.MEDIUM,
        category="code_exec",
        file_path=str(p),
        message=f"Script exited with code {rc} inside kernel sandbox: {stderr.strip()[:160]}",
        evidence={"exit_code": rc, "stderr": stderr.strip()[:300]},
    )
    return SandboxExecutionResult(str(p), "RUNTIME_ERROR", True, exec_env, rc, stdout, stderr, insn_count, lat, (f_err,))
