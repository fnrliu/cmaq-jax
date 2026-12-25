"""Automatic hardware detection and continuous memory-budget chunking/rematerialization.

Detects the active JAX device (NVIDIA CUDA GPU + VRAM via PJRT ``memory_stats`` /
``nvidia-smi`` / device-name fallback, or CPU + host RAM) and sizes operator chunks
(``chem_chunk_size``, ``aero_chunk_z``, ``phot_chunk_y``, ``cld_chunk_y``) and
rematerialization flags (``checkpoint_chunks``, ``checkpoint_operators``) continuously
from estimated usable memory, domain shape ``(nz, ny, nx)``, execution mode
(``forward``, ``ddm``, ``hddm``, ``adjoint``, ``hvp``), and numerical precision
(``fp64``, ``mixed``).

The chemistry chunk is the smaller of a memory cap and a speed target. Each chunk
runs the gas solver until its stiffest cell finishes, so beyond the size that keeps the
GPU's streaming multiprocessors (SMs) busy, larger chunks only add lockstep waste. The
speed target scales with the GPU's SM count and does not depend on the grid. The grid
matters only through the memory cap (see ``_chem_cells_per_sm``).

Any parameter explicitly overridden by the user in YAML (non-``None``, non-``"auto"``)
takes precedence over the auto-tuned value.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any
import warnings


@dataclass(frozen=True)
class HardwareInfo:
    """Detected compute backend and memory capacity."""

    platform: str  # "gpu" | "cpu" | "tpu"
    device_kind: str
    vram_gb: float | None  # Total/usable GPU VRAM [GiB], or None on CPU
    cpu_ram_gb: float | None
    cpu_count: int
    vram_free_gb: float | None = None  # Reported free GPU VRAM [GiB] from cudart/nvidia-smi
    jax_in_use_gb: float = 0.0  # Current JAX device reserved/in-use bytes [GiB] (avoids double-counting)
    vram_source: str | None = None  # "cudart" | "nvidia-smi" | "memory_stats" | "device_kind" | None
    sm_count: int | None = None  # GPU streaming multiprocessor count, or None (CPU / unknown)
    sm_source: str | None = None  # "pjrt" | "cudart" | "device_kind" | None


@dataclass(frozen=True)
class AutoChunkProfile:
    """Resolved chunking and rematerialization settings for a 3D run."""

    chem_chunk_size: int | None
    aero_chunk_z: int | None
    phot_chunk_y: int | None
    cld_chunk_y: int | None
    checkpoint_chunks: bool
    checkpoint_operators: bool
    work_budget_gb: float
    hardware: HardwareInfo
    chem_chunk_basis: str = "memory"  # "speed" | "memory" | "user" | "unchunked"
    chem_chunk_target: int | None = None  # speed target [cells] before memory capping


# Calibrated single-device memory-model constants (GiB, forward fp64 reference on 12SE1 35x80x100):
#   - Base resident 3D state + forcing + hourly accumulators: ~12 KB / cell (~3.3 GiB for 280k cells)
#   - GPU safety reserve: 28% for XLA workspace, allocator fragmentation, and CUDA driver overhead
#   - Single-operator working scratch share: 35% of remaining working budget
_GPU_USABLE_FRAC: float = 0.72
_CPU_USABLE_FRAC: float = 0.40
_OP_BUDGET_FRAC: float = 0.35
_BASE_STATE_GB_PER_CELL_FP64: float = 1.2e-5  # ~12 KiB/cell -> 3.36 GiB on 280k cells

_STATE_MODE_MULT: dict[str, float] = {
    "forward": 1.0,
    "ddm": 2.0,
    "hddm": 3.0,
    "adjoint": 2.5,
    "hvp": 4.0,
}

_OP_MODE_MULT: dict[str, float] = {
    "forward": 1.0,
    "ddm": 2.0,
    "hddm": 3.5,
    "adjoint": 7.0,
    "hvp": 14.0,
}

# Operator peak scratch per chunk unit at forward fp64 (GiB)
_CHEM_GB_PER_CELL: float = 0.00055       # ROS3 Jacobian + sparse LU + 3 stages (~0.55 GiB / 1k cells)
_AERO_GB_PER_LAYER_REF: float = 0.65     # ISORROPIA II + ORGAER + microphysics per 80x100 horizontal layer
_PHOT_GB_PER_ROW_REF: float = 0.075      # Two-stream radiative transfer per 100-col row
_CLD_GB_PER_ROW_REF: float = 0.075       # RESCLD + CONVCLD_ACM + AQCHEM per 100-col row

_REF_HORIZ_CELLS: float = 8000.0  # 12SE1 ny*nx = 80*100
_REF_NX: float = 100.0            # 12SE1 nx = 100
_CHEM_MIN_CHUNK: int = 256
# Speed-optimal chemistry chunk, in cells per SM. Measured on one captured 12SE1 17 UTC
# chemistry step (cb6r5_ae7_aq, fp64), best size of each sweep:
#   L4   (58 SMs):  EBI 4096 (71 per SM), ROS3 1536 (26 per SM; 1024 is 1% slower, 4096 20%)
#   A100 (108 SMs): EBI 8192 (76 per SM), ROS3 6144-12288 (57-114 per SM, within 2%)
# ROS3 is dominated by float64 arithmetic, which saturates GPUs with slow float64 (L4 and
# other graphics-class chips) at small chunks. H100/H200/GH200/B200 are not measured yet.
# An explicit ``chem_chunk_size`` always overrides these values.
_CHEM_CELLS_PER_SM_FWD: float = 72.0
_CHEM_CELLS_PER_SM_FWD_ROS3_SLOW_FP64: float = 26.0
# DDM/HDDM/adjoint/HVP hold extra derivative arrays per cell and have not been swept.
_CHEM_CELLS_PER_SM_SENS: float = 18.0
# GPUs whose float64 rate is 1/2 to 1/3 of float32. Any other GPU is treated as slow.
_FAST_FP64_KIND = re.compile(r"(?<![A-Z0-9])(?:V100|A30|A100|A800|G?H100|H800|G?H200|G?B200)(?![0-9])")
# CPU has no SM count; small chunks also limit lockstep cost there (provisional).
_CPU_CHEM_TARGET_CELLS: int = 1024
# Fallback SM counts by device name (checked in order; more specific names first).
_SM_COUNT_BY_KIND: tuple[tuple[str, int], ...] = (
    ("B200", 148),
    ("H200", 132),
    ("H100 NVL", 132),
    ("H100 PCIE", 114),
    ("H100", 132),
    ("A100", 108),
    ("L40S", 142),
    ("L40", 142),
    ("A10G", 80),
    ("A10", 72),
    ("A6000", 84),
    ("A40", 84),
    ("L4", 58),
    ("V100", 80),
    ("T4", 40),
    ("4090", 128),
    ("3090", 82),
)
_CHEM_MAX_CHUNK: int = 32768
_CHEM_WARP_ALIGN: int = 64


def _parse_vram_gb_from_device_kind(device_kind: str) -> float | None:
    """Best-effort VRAM fallback from GPU model name when PJRT memory_stats is unavailable."""
    s = device_kind.upper()
    m = re.search(r"(\d+)\s*GB", s)
    if m:
        return float(int(m.group(1)))
    if "B200" in s:
        return 192.0
    if "H200" in s:
        return 141.0
    if "H100 NVL" in s:
        return 94.0
    if "H100" in s or "A100" in s:
        return 80.0
    if "L40" in s or "A6000" in s or "A40" in s:
        return 48.0
    if "L4" in s or "A10" in s or "4090" in s or "3090" in s:
        return 24.0
    if "T4" in s or "V100" in s:
        return 16.0
    return None


def _parse_sm_count_from_device_kind(device_kind: str) -> int | None:
    """Best-effort SM count from the GPU model name."""
    s = device_kind.upper()
    for key, n_sm in _SM_COUNT_BY_KIND:
        if key in s:
            return n_sm
    return None


def _candidate_cudart_libs() -> list[str]:
    """Return candidate ``libcudart`` names and wheel/toolkit paths to probe via ``ctypes``."""
    candidates: list[str] = ["libcudart.so", "libcudart.so.12", "libcudart.so.11.0"]
    seen: set[str] = set(candidates)

    def _add_dir(lib_dir: Path) -> None:
        if not lib_dir.is_dir():
            return
        for pattern in ("libcudart.so.12", "libcudart.so", "libcudart.so.*"):
            for p in sorted(lib_dir.glob(pattern)):
                s = str(p)
                if s not in seen and p.is_file():
                    seen.add(s)
                    candidates.append(s)

    try:
        spec = importlib.util.find_spec("nvidia.cuda_runtime")
        if spec is not None:
            locs = list(spec.submodule_search_locations or ())
            if spec.origin:
                locs.append(str(Path(spec.origin).parent))
            for loc in locs:
                _add_dir(Path(loc) / "lib")
    except Exception:
        pass

    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var, "").strip()
        if root:
            _add_dir(Path(root) / "lib64")
    _add_dir(Path("/usr/local/cuda/lib64"))
    return candidates


def _resolve_local_hardware_id(device: Any | None = None) -> int:
    """Return the process-local CUDA device ordinal for ``device`` (default ``0``)."""
    raw_idx = getattr(device, "local_hardware_id", None) if device is not None else None
    if raw_idx is None and device is not None:
        raw_idx = getattr(device, "id", 0)
    try:
        return max(0, int(raw_idx)) if raw_idx is not None else 0
    except Exception:
        return 0


def _query_cuda_mem_get_info_gb(
    device: Any | None = None,
) -> tuple[float | None, float | None]:
    """Query ``(total_gib, free_gib)`` directly from CUDA via ``cudaMemGetInfo``.

    Calls ``cudaSetDevice(local_hardware_id)`` first so multi-GPU processes query
    the target JAX device (restoring the previous CUDA device afterward). Respects
    ``CUDA_VISIBLE_DEVICES``, ``CUDA_DEVICE_ORDER``, UUIDs, and MIG slices
    automatically without relying on ``nvidia-smi``'s PCI-bus device numbering.
    """
    dev_id = _resolve_local_hardware_id(device)
    for libname in _candidate_cudart_libs():
        try:
            cudart = ctypes.CDLL(libname)
            prev_dev = ctypes.c_int(-1)
            got_prev = False
            try:
                got_prev = cudart.cudaGetDevice(ctypes.byref(prev_dev)) == 0
            except Exception:
                got_prev = False
            try:
                if cudart.cudaSetDevice(ctypes.c_int(dev_id)) != 0:
                    continue
                free_b = ctypes.c_size_t(0)
                total_b = ctypes.c_size_t(0)
                rc = cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
                if rc == 0 and total_b.value > 0:
                    return (
                        float(total_b.value) / (1024.0 ** 3),
                        float(free_b.value) / (1024.0 ** 3),
                    )
            finally:
                if got_prev and prev_dev.value >= 0 and prev_dev.value != dev_id:
                    try:
                        cudart.cudaSetDevice(prev_dev)
                    except Exception:
                        pass
        except Exception:
            continue
    return None, None


def _query_cuda_sm_count(device: Any | None = None) -> int | None:
    """Query the SM count via ``cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)``."""
    dev_id = _resolve_local_hardware_id(device)
    for libname in _candidate_cudart_libs():
        try:
            cudart = ctypes.CDLL(libname)
            val = ctypes.c_int(0)
            # cudaDevAttrMultiProcessorCount = 16
            if cudart.cudaDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(16), ctypes.c_int(dev_id)) == 0 and val.value > 0:
                return int(val.value)
        except Exception:
            continue
    return None


def _resolve_sm_count(device: Any | None, device_kind: str) -> tuple[int | None, str | None]:
    """Return ``(sm_count, source)`` from PJRT ``core_count``, cudart, or the device name."""
    try:
        cc = getattr(device, "core_count", None) if device is not None else None
        if cc is not None and int(cc) > 0:
            return int(cc), "pjrt"
    except Exception:
        pass
    n = _query_cuda_sm_count(device)
    if n is not None:
        return n, "cudart"
    n = _parse_sm_count_from_device_kind(device_kind)
    if n is not None:
        return n, "device_kind"
    return None, None


def _has_fast_fp64(device_kind: str) -> bool:
    """Whether the GPU model has full-rate (data-center class) ``float64`` hardware."""
    return _FAST_FP64_KIND.search(str(device_kind).upper()) is not None


def _chem_cells_per_sm(device_kind: str, *, mode: str, chem_solver: str) -> float:
    """Chemistry cells per SM that gave the shortest wall time (see the constants above)."""
    if mode != "forward":
        return _CHEM_CELLS_PER_SM_SENS
    if chem_solver == "ros3" and not _has_fast_fp64(device_kind):
        return _CHEM_CELLS_PER_SM_FWD_ROS3_SLOW_FP64
    return _CHEM_CELLS_PER_SM_FWD


def _chem_speed_target(
    hw: "HardwareInfo", *, mode: str = "forward", chem_solver: str = "ros3"
) -> int | None:
    """Speed-optimal chemistry chunk target in cells (``None`` if unknown)."""
    if hw.platform == "gpu":
        n_sm = hw.sm_count if hw.sm_count else _parse_sm_count_from_device_kind(hw.device_kind)
        if n_sm:
            per_sm = _chem_cells_per_sm(hw.device_kind, mode=mode, chem_solver=chem_solver)
            return max(_CHEM_MIN_CHUNK, int(round(per_sm * float(n_sm))))
        return None
    if hw.platform == "cpu":
        return _CPU_CHEM_TARGET_CELLS
    return None


def _resolve_nvidia_smi_gpu_id(device: Any | None = None) -> str:
    """Resolve the physical GPU index/UUID for ``nvidia-smi -i`` respecting ``CUDA_VISIBLE_DEVICES``."""
    raw_idx = getattr(device, "local_hardware_id", None)
    if raw_idx is None:
        raw_idx = getattr(device, "id", 0)
    try:
        local_idx = max(0, int(raw_idx))
    except Exception:
        local_idx = 0

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        tokens = [t.strip() for t in cvd.split(",") if t.strip()]
        chosen = tokens[local_idx] if (tokens and local_idx < len(tokens)) else (tokens[0] if tokens else str(local_idx))
        if chosen.isdigit() and os.environ.get("CUDA_DEVICE_ORDER", "").strip().upper() != "PCI_BUS_ID":
            warnings.warn(
                f"CUDA_VISIBLE_DEVICES={cvd!r} uses integer GPU index {chosen!r} without "
                "CUDA_DEVICE_ORDER=PCI_BUS_ID; nvidia-smi -i uses PCI bus order which can "
                "differ from CUDA's fastest-first numbering on heterogeneous multi-GPU nodes.",
                UserWarning,
                stacklevel=2,
            )
        return chosen
    return str(local_idx)


def _query_nvidia_smi_vram_total_and_free_gb(
    gpu_id: str | None = None,
) -> tuple[float | None, float | None]:
    """Query ``nvidia-smi`` for ``(total_gib, free_gib)`` on the target GPU, or ``(None, None)``."""
    cmd = ["nvidia-smi"]
    if gpu_id is not None and str(gpu_id).strip():
        cmd.extend(["-i", str(gpu_id).strip()])
    cmd.extend(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
    try:
        out = subprocess.check_output(
            cmd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        first = out.strip().splitlines()[0].strip()
        parts = [p.strip() for p in first.split(",")]
        tot = float(parts[0]) / 1024.0 if len(parts) >= 1 and float(parts[0]) > 0.0 else None
        free = float(parts[1]) / 1024.0 if len(parts) >= 2 and float(parts[1]) >= 0.0 else None
        return tot, free
    except Exception:
        pass
    return None, None


def _query_nvidia_smi_vram_gb(gpu_id: str | None = None) -> float | None:
    """Fallback GPU memory query via ``nvidia-smi`` (returns total GiB for target GPU, or None)."""
    tot, _ = _query_nvidia_smi_vram_total_and_free_gb(gpu_id=gpu_id)
    return tot


def _detect_cpu_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return float(pages * page_sz) / (1024.0 ** 3)
    except Exception:
        pass
    return None


def detect_hardware(device: Any | None = None) -> HardwareInfo:
    """Inspect the active JAX device and return :class:`HardwareInfo`."""
    if device is None:
        import jax

        devs = jax.devices()
        device = devs[0] if devs else None

    cpu_count = int(os.cpu_count() or 1)
    cpu_ram_gb = _detect_cpu_ram_gb()

    if device is None:
        return HardwareInfo(
            platform="cpu",
            device_kind="cpu",
            vram_gb=None,
            cpu_ram_gb=cpu_ram_gb,
            cpu_count=cpu_count,
        )

    platform = str(getattr(device, "platform", "cpu")).lower()
    device_kind = str(getattr(device, "device_kind", platform))
    vram_gb: float | None = None
    vram_free_gb: float | None = None
    jax_in_use_gb: float = 0.0
    vram_source: str | None = None

    if platform == "gpu":
        try:
            stats = device.memory_stats()
            if isinstance(stats, dict):
                blim = stats.get("bytes_limit")
                if blim is not None and float(blim) > 0.0:
                    vram_gb = float(blim) / (1024.0 ** 3)
                    vram_source = "memory_stats"
                # Prefer allocator-reserved pool bytes over bytes_in_use so JAX's own
                # cached free blocks are not misattributed to other processes.
                b_held = (
                    stats.get("pool_bytes")
                    or stats.get("bytes_reserved")
                    or stats.get("bytes_in_use")
                )
                if b_held is not None and float(b_held) > 0.0:
                    jax_in_use_gb = float(b_held) / (1024.0 ** 3)
        except Exception:
            vram_gb = None
        cu_tot, cu_free = _query_cuda_mem_get_info_gb(device)
        if cu_tot is not None or cu_free is not None:
            vram_free_gb = cu_free
            vram_source = "cudart"
            if vram_gb is None:
                vram_gb = cu_tot
        else:
            gpu_id = _resolve_nvidia_smi_gpu_id(device)
            smi_tot, smi_free = _query_nvidia_smi_vram_total_and_free_gb(gpu_id=gpu_id)
            if smi_tot is not None or smi_free is not None:
                vram_free_gb = smi_free
                vram_source = "nvidia-smi"
                if vram_gb is None:
                    vram_gb = smi_tot
        if vram_gb is None:
            vram_gb = _parse_vram_gb_from_device_kind(device_kind)
            if vram_gb is not None:
                vram_source = "device_kind"

    sm_count, sm_source = (None, None)
    if platform == "gpu":
        sm_count, sm_source = _resolve_sm_count(device, device_kind)

    return HardwareInfo(
        platform=platform,
        device_kind=device_kind,
        vram_gb=vram_gb,
        cpu_ram_gb=cpu_ram_gb,
        cpu_count=cpu_count,
        vram_free_gb=vram_free_gb,
        jax_in_use_gb=jax_in_use_gb,
        vram_source=vram_source,
        sm_count=sm_count,
        sm_source=sm_source,
    )


def _is_auto(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip().lower() == "auto":
        return True
    return False


def _tighten_axis_chunk(n: int, c_max: int) -> int:
    """Choose a balanced, low-padding chunk size ``<= c_max`` along an axis of length ``n``.

    Because ``jax.lax.scan`` edge-pads the final chunk to a uniform static shape,
    an unaligned memory-budget cap ``c_max`` can waste substantial compute on dummy
    slices (e.g., ``c_max=34`` on ``nz=35`` runs ``2 * 34 = 68`` layers).
    Tightening to ``c = ceil(n / k)`` for ``k = ceil(n / c_max)`` preserves the
    exact same scan count ``k`` with minimal padding and strictly lower peak memory.
    If one extra scan step (``k + 1``) lands on an exact divisor of ``n`` (zero
    padding) or eliminates at least 5% wasted work, ``k + 1`` is chosen instead;
    this choice remains mathematically guaranteed monotonically non-decreasing in
    ``c_max`` for every ``n``.
    """
    n_i = max(1, int(n))
    c_cap = max(1, min(n_i, int(c_max)))
    if c_cap >= n_i:
        return n_i

    k = (n_i + c_cap - 1) // c_cap
    c_k = (n_i + k - 1) // k
    pad_k = k * c_k - n_i
    if pad_k == 0:
        return c_k

    k_next = k + 1
    if k_next <= n_i:
        c_next = (n_i + k_next - 1) // k_next
        pad_next = k_next * c_next - n_i
        if pad_next == 0 or (pad_k - pad_next) * 20 >= n_i:
            return c_next
    return c_k


def _tighten_cell_chunk(
    n_cells: int,
    raw_val: float,
    *,
    low: int,
    high: int,
    align: int = _CHEM_WARP_ALIGN,
) -> int:
    """Choose a warp-aligned, low-padding flattened cell chunk size within ``[low, high]``."""
    n_i = max(1, int(n_cells))
    hi = min(int(high), n_i)
    lo = min(int(low), hi)
    if hi <= lo:
        return max(1, hi)

    clamped = max(lo, min(hi, int(math.floor(raw_val))))
    if clamped >= n_i:
        return n_i

    eff_align = int(align) if lo >= int(align) else 1
    c_cap = max(lo, (clamped // eff_align) * eff_align)
    k = (n_i + c_cap - 1) // c_cap
    c_raw = (n_i + k - 1) // k
    # Rounding c_raw up to eff_align stays <= c_cap because c_cap is aligned and k * c_cap >= n_i.
    c_k = min(c_cap, ((c_raw + eff_align - 1) // eff_align) * eff_align)
    pad_k = k * c_k - n_i
    if pad_k == 0:
        return c_k

    k_next = k + 1
    if k_next <= n_i:
        c_raw_next = (n_i + k_next - 1) // k_next
        c_next = ((c_raw_next + eff_align - 1) // eff_align) * eff_align
        if c_next >= eff_align:
            pad_next = k_next * c_next - n_i
            if pad_next == 0 or (pad_k - pad_next) * 50 >= n_i:
                return c_next
    return c_k


def resolve_auto_chunk_profile(
    *,
    nz: int,
    ny: int,
    nx: int,
    mode: str = "forward",
    precision: str = "fp64",
    chem_solver: str = "ros3",
    hardware: HardwareInfo | None = None,
    chem_chunk_size: int | str | None = "auto",
    aero_chunk_z: int | str | None = "auto",
    phot_chunk_y: int | str | None = "auto",
    cld_chunk_y: int | str | None = "auto",
    checkpoint_chunks: bool | str | None = "auto",
    checkpoint_operators: bool | str | None = "auto",
    vram_headroom_gb: float = 0.0,
    max_vram_gb: float | None = None,
) -> AutoChunkProfile:
    """Compute memory-safe chunk sizes and rematerialization flags from a continuous memory budget.

    Scales smoothly with device memory (16 GB T4, 24 GB L4, 40 GB A100, 80-94 GB H100,
    141 GB H200, 192 GB B200+, or CPU host RAM), domain dimensions ``(nz, ny, nx)``,
    mode (``forward``, ``ddm``, ``hddm``, ``adjoint``, ``hvp``), and precision
    (``fp64``, ``mixed``). ``chem_solver`` (``ros3``, ``ebi``) selects the chemistry
    speed target. Explicit user overrides (non-``None``, non-``"auto"``) always take
    precedence.

    Shared-GPU headroom controls:
        - ``vram_headroom_gb``: Extra GiB reserved before chunk sizing (default ``0.0``).
        - ``max_vram_gb``: Optional hard cap ``[GiB]`` on assumed GPU VRAM capacity.
        - When ``XLA_PYTHON_CLIENT_PREALLOCATE`` is disabled (``false``/``0``) and
          ``hardware.vram_free_gb`` is available, the assumed GPU capacity is also
          bounded by ``hardware.vram_free_gb`` so co-located processes do not cause OOM.
    """
    headroom_gb = float(vram_headroom_gb)
    if headroom_gb < 0.0:
        raise ValueError(f"vram_headroom_gb must be >= 0, got {vram_headroom_gb}")
    if max_vram_gb is not None and float(max_vram_gb) <= 0.0:
        raise ValueError(f"max_vram_gb must be > 0, got {max_vram_gb}")

    hw = hardware if hardware is not None else detect_hardware()
    nz_i, ny_i, nx_i = max(1, int(nz)), max(1, int(ny)), max(1, int(nx))
    n_cells = nz_i * ny_i * nx_i
    mode_l = str(mode).strip().lower()
    prec_l = str(precision).strip().lower()
    solver_l = str(chem_solver).strip().lower()
    if solver_l not in ("ros3", "ebi"):
        raise ValueError(f"chem_solver must be 'ros3' or 'ebi', got {chem_solver!r}")
    is_rev = mode_l in ("adjoint", "hvp")

    prec_mult = 0.65 if prec_l == "mixed" else 1.0
    state_mult = _STATE_MODE_MULT.get(mode_l, 1.0)
    op_mult = _OP_MODE_MULT.get(mode_l, 1.0)

    if hw.platform == "gpu":
        total_mem_gb = hw.vram_gb if hw.vram_gb is not None else 24.0
        prealloc_off = os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").strip().lower() in (
            "false",
            "0",
            "no",
        )
        if prealloc_off and hw.vram_free_gb is not None and hw.vram_free_gb > 0.0:
            # Add back JAX's own bytes_in_use (e.g. already-loaded state0) so base_state_gb
            # is not subtracted twice while co-located processes' VRAM usage still caps total.
            available_for_process_gb = float(hw.vram_free_gb) + max(0.0, float(hw.jax_in_use_gb))
            total_mem_gb = min(total_mem_gb, available_for_process_gb)
        if max_vram_gb is not None:
            total_mem_gb = min(total_mem_gb, float(max_vram_gb))
        usable_mem_gb = max(1.0, _GPU_USABLE_FRAC * total_mem_gb - headroom_gb)
    else:
        total_mem_gb = hw.cpu_ram_gb if hw.cpu_ram_gb is not None else 16.0
        usable_mem_gb = max(1.0, _CPU_USABLE_FRAC * total_mem_gb - headroom_gb)

    base_state_gb = n_cells * _BASE_STATE_GB_PER_CELL_FP64 * prec_mult * state_mult
    work_budget_gb = max(1.0, usable_mem_gb - base_state_gb)
    op_budget_gb = _OP_BUDGET_FRAC * work_budget_gb
    eff_op_budget_gb = op_budget_gb / (op_mult * prec_mult)

    # Continuous operator chunk sizing with balanced scan tightening (minimizes lax.scan padding)
    raw_chem_mem = eff_op_budget_gb / _CHEM_GB_PER_CELL
    chem_target = _chem_speed_target(hw, mode=mode_l, chem_solver=solver_l)
    if chem_target is not None and chem_target < raw_chem_mem:
        raw_chem, chem_basis = float(chem_target), "speed"
    else:
        raw_chem, chem_basis = raw_chem_mem, "memory"
    d_chem = _tighten_cell_chunk(
        n_cells,
        raw_chem,
        low=min(_CHEM_MIN_CHUNK, n_cells),
        high=min(_CHEM_MAX_CHUNK, n_cells),
    )

    horiz_scale = float(ny_i * nx_i) / _REF_HORIZ_CELLS
    aero_cost_per_z = _AERO_GB_PER_LAYER_REF * max(0.05, horiz_scale)
    d_az = _tighten_axis_chunk(nz_i, int(math.floor(eff_op_budget_gb / aero_cost_per_z)))

    col_scale = float(nx_i) / _REF_NX
    phot_cost_per_y = _PHOT_GB_PER_ROW_REF * max(0.05, col_scale)
    cld_cost_per_y = _CLD_GB_PER_ROW_REF * max(0.05, col_scale)
    d_py = _tighten_axis_chunk(ny_i, int(math.floor(eff_op_budget_gb / phot_cost_per_y)))
    d_cy = _tighten_axis_chunk(ny_i, int(math.floor(eff_op_budget_gb / cld_cost_per_y)))

    # Rematerialization only saves memory when there is a reverse pass (adjoint / hvp).
    # Forward, DDM and HDDM keep no reverse tape, so it would only add overhead there.
    d_ckpt_c = is_rev
    d_ckpt_o = is_rev

    def _resolve_int_chunk(user_val: int | str | None, auto_val: int, upper: int) -> int | None:
        if _is_auto(user_val):
            return min(auto_val, upper)
        ival = int(user_val)  # type: ignore[arg-type]
        return min(ival, upper) if ival > 0 else None

    def _resolve_bool(user_val: bool | str | None, auto_val: bool) -> bool:
        if _is_auto(user_val):
            return bool(auto_val)
        if isinstance(user_val, bool):
            return user_val
        raise ValueError(
            f"Expected YAML boolean (true/false) or 'auto', got {user_val!r} ({type(user_val).__name__})."
        )

    chem_resolved = _resolve_int_chunk(chem_chunk_size, d_chem, n_cells)
    if not _is_auto(chem_chunk_size):
        chem_basis = "user" if chem_resolved is not None else "unchunked"

    return AutoChunkProfile(
        chem_chunk_size=chem_resolved,
        aero_chunk_z=_resolve_int_chunk(aero_chunk_z, d_az, nz_i),
        phot_chunk_y=_resolve_int_chunk(phot_chunk_y, d_py, ny_i),
        cld_chunk_y=_resolve_int_chunk(cld_chunk_y, d_cy, ny_i),
        checkpoint_chunks=_resolve_bool(checkpoint_chunks, d_ckpt_c),
        checkpoint_operators=_resolve_bool(checkpoint_operators, d_ckpt_o),
        work_budget_gb=work_budget_gb,
        hardware=hw,
        chem_chunk_basis=chem_basis,
        chem_chunk_target=chem_target,
    )


def format_auto_chunk_summary(profile: AutoChunkProfile) -> str:
    """Return a concise one-line human-readable summary of hardware and resolved chunking."""
    hw = profile.hardware
    mem_str = (
        f"{hw.vram_gb:.1f} GB VRAM"
        if hw.vram_gb is not None
        else (f"{hw.cpu_ram_gb:.1f} GB RAM, {hw.cpu_count} cores" if hw.cpu_ram_gb else f"{hw.cpu_count} cores")
    )
    return (
        f"{hw.device_kind} ({hw.platform}, {mem_str}, budget={profile.work_budget_gb:.1f} GB) -> "
        f"chem={profile.chem_chunk_size} [{profile.chem_chunk_basis}"
        f"{f', {hw.sm_count} SMs' if hw.sm_count else ''}], aero_z={profile.aero_chunk_z}, "
        f"phot_y={profile.phot_chunk_y}, cld_y={profile.cld_chunk_y}, "
        f"ckpt_chunks={profile.checkpoint_chunks}, ckpt_ops={profile.checkpoint_operators}"
    )
