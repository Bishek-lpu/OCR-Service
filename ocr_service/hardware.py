"""Detect the machine (CPU cores, RAM, container limits, GPUs) and size the OCR pool to it."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Hardware:
    system: str
    machine: str
    logical_cpus: int
    physical_cpus: int
    cpu_quota: float | None      # container CPU limit (cgroups), None = no limit
    performance_cores: int | None  # Apple Silicon P-cores
    total_ram_mb: int
    usable_ram_mb: int
    nvidia_gpus: int

    @property
    def cores(self) -> int:
        """Cores OCR can really use: physical cores, capped by any container limit."""
        n = self.physical_cpus
        if self.cpu_quota:
            n = min(n, max(1, int(self.cpu_quota)))
        return max(1, n)

    def summary(self) -> str:
        parts = [f"{self.system}/{self.machine}",
                 f"{self.physical_cpus} physical / {self.logical_cpus} logical CPUs"]
        if self.performance_cores:
            parts.append(f"{self.performance_cores} performance cores")
        if self.cpu_quota:
            parts.append(f"container CPU limit {self.cpu_quota:g}")
        parts.append(f"RAM {self.total_ram_mb / 1024:.1f} GB ({self.usable_ram_mb / 1024:.1f} GB usable)")
        if self.nvidia_gpus:
            parts.append(f"{self.nvidia_gpus} NVIDIA GPU(s)")
        return ", ".join(parts)


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _sysctl(name: str) -> int | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2)
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _logical_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _physical_cpus(system: str, logical: int) -> int:
    if system == "Darwin":
        return _sysctl("hw.physicalcpu") or logical
    if system == "Linux":
        info = _read("/proc/cpuinfo")
        if info:
            cores, phys = set(), "0"
            for line in info.splitlines():
                key, _, val = line.partition(":")
                key = key.strip()
                if key == "physical id":
                    phys = val.strip()
                elif key == "core id":
                    cores.add((phys, val.strip()))
            if cores:
                # respect CPU affinity (e.g. taskset / docker --cpuset-cpus)
                return max(1, min(len(cores), logical))
    return logical


def _cpu_quota() -> float | None:
    v2 = _read("/sys/fs/cgroup/cpu.max")            # cgroup v2: "200000 100000" or "max 100000"
    if v2:
        quota, _, period = v2.partition(" ")
        if quota != "max" and period:
            return int(quota) / int(period)
        return None
    q, p = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q and p and int(q) > 0:
        return int(q) / int(p)
    return None


def _ram_mb(system: str) -> tuple[int, int]:
    total = 0
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
    except (ValueError, OSError, AttributeError):
        pass
    if not total and system == "Darwin":
        total = (_sysctl("hw.memsize") or 0) // (1024 * 1024)
    total = total or 4096

    usable = int(total * 0.75)                      # macOS / unknown: leave room for the OS
    meminfo = _read("/proc/meminfo")
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                usable = int(line.split()[1]) // 1024
    limit = _read("/sys/fs/cgroup/memory.max") or _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit and limit.isdigit():
        usable = min(usable, int(limit) // (1024 * 1024))
    return total, usable


def _nvidia_gpus() -> int:
    if not shutil.which("nvidia-smi"):
        return 0
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3)
        return sum(1 for line in out.stdout.splitlines() if line.startswith("GPU "))
    except (OSError, subprocess.SubprocessError):
        return 0


def detect() -> Hardware:
    system = platform.system()
    logical = _logical_cpus()
    total, usable = _ram_mb(system)
    return Hardware(
        system=system,
        machine=platform.machine(),
        logical_cpus=logical,
        physical_cpus=_physical_cpus(system, logical),
        cpu_quota=_cpu_quota(),
        performance_cores=_sysctl("hw.perflevel0.physicalcpu") if system == "Darwin" else None,
        total_ram_mb=total,
        usable_ram_mb=usable,
        nvidia_gpus=_nvidia_gpus(),
    )


@dataclass(frozen=True)
class Plan:
    workers: int
    cpu_threads: int
    max_queue: int
    reason: str


def plan(hw: Hardware, profile: str = "balanced", worker_mem_mb: int = 900,
         langs: int = 1, gpu: bool = False) -> Plan:
    """
    Pick workers x threads for this machine.

    throughput: 1 thread per worker, one worker per core  -> most requests/second
    balanced:   2 threads per worker                       -> good req/s and latency (default)
    latency:    up to 8 threads per worker                 -> fastest single big file
    """
    cores = hw.cores
    if gpu:
        gpus = max(1, hw.nvidia_gpus)
        workers = gpus * 2                      # 2 processes per GPU overlap CPU and GPU work
        threads = max(1, cores // workers)
    else:
        threads = {"throughput": 1, "latency": min(cores, 8)}.get(profile, 2 if cores >= 4 else 1)
        workers = max(1, cores // threads)

    # Every worker holds its own model copy: never start more than RAM allows.
    per_worker = worker_mem_mb * max(1, langs)
    ram_cap = max(1, (hw.usable_ram_mb - 1024) // per_worker)
    reason = f"{profile} profile on {cores} core(s)"
    if workers > ram_cap:
        workers = ram_cap
        reason += f", capped to {ram_cap} worker(s) by RAM"
    return Plan(workers=workers, cpu_threads=threads,
                max_queue=queue_size(hw, workers, per_worker), reason=reason)


def queue_size(hw: Hardware, workers: int, per_worker_mb: int = 900) -> int:
    """
    How many requests may wait for a worker. Waiting is better than a 503,
    but each waiting upload holds up to ~10 MB (+ decode buffers) in RAM.
    """
    wanted = max(64, workers * 16)
    spare_mb = hw.usable_ram_mb - 1024 - workers * per_worker_mb
    return max(workers * 2, min(wanted, spare_mb // 20))
