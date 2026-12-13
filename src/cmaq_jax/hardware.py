"""Automatic hardware detection and continuous memory-budget chunking/rematerialization.

Detects the active JAX device (NVIDIA CUDA GPU + VRAM via PJRT ``memory_stats`` /
``nvidia-smi`` / device-name fallback, or CPU + host RAM) and sizes operator chunks
(``chem_chunk_size``, ``aero_chunk_z``, ``phot_chunk_y``, ``cld_chunk_y``) and
rematerialization flags (``checkpoint_chunks``, ``checkpoint_operators``) continuously
from estimated usable memory, domain shape ``(nz, ny, nx)``, execution mode
(``forward``, ``ddm``, ``hddm``, ``adjoint``, ``hvp``), and numerical precision
(``fp64``, ``mixed``).

Any parameter explicitly overridden by the user in YAML (non-``None``, non-``"auto"``)
takes precedence over the auto-tuned value.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import subprocess
from typing import Any


@dataclass(frozen=True)
class HardwareInfo:
    """Detected compute backend and memory capacity."""

    platform: str  # "gpu" | "cpu" | "tpu"
    device_kind: str
    vram_gb: float | None  # Total/usable GPU VRAM [GiB], or None on CPU
    cpu_ram_gb: float | None
    cpu_count: int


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


# Calibrated single-device memory-model constants (GiB, forward fp64 reference on 12SE1 35x80x100):
#   - Base resident 3D state + forcing + hourly accumulators: ~12 KB / cell (~3.3 GiB for 280k cells)
#   - GPU safety reserve: 28% for XLA workspace, allocator fragmentation, and CUDA driver overhead
#   - Single-operator working scratch share: 35% of remaining working budget
_GPU_USABLE_FRAC: float = 0.72
_CPU_USABLE_FRAC: float = 0.40
_OP_BUDGET_FRAC: float = 0.35
_BASE_STATE_GB_PER_CELL_FP64: float = 1.2e-5  # ~12 KiB/cell -> 3.36 GiB on 280k cells
_REMAT_BUDGET_THRESHOLD_GB: float = 12.0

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


def _query_nvidia_smi_vram_gb() -> float | None:
    """Fallback GPU memory query via ``nvidia-smi`` (returns GiB for device 0, or None)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        first = out.strip().splitlines()[0].strip()
        mib = float(first)
        if mib > 0.0:
            return mib / 1024.0
    except Exception:
        pass
    return None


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

    if platform == "gpu":
        try:
            stats = device.memory_stats()
            if isinstance(stats, dict):
                blim = stats.get("bytes_limit")
                if blim is not None and float(blim) > 0.0:
                    vram_gb = float(blim) / (1024.0 ** 3)
        except Exception:
            vram_gb = None
        if vram_gb is None:
            vram_gb = _query_nvidia_smi_vram_gb()
        if vram_gb is None:
            vram_gb = _parse_vram_gb_from_device_kind(device_kind)

    return HardwareInfo(
        platform=platform,
        device_kind=device_kind,
        vram_gb=vram_gb,
        cpu_ram_gb=cpu_ram_gb,
        cpu_count=cpu_count,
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
    hardware: HardwareInfo | None = None,
    chem_chunk_size: int | str | None = "auto",
    aero_chunk_z: int | str | None = "auto",
    phot_chunk_y: int | str | None = "auto",
    cld_chunk_y: int | str | None = "auto",
    checkpoint_chunks: bool | str | None = "auto",
    checkpoint_operators: bool | str | None = "auto",
) -> AutoChunkProfile:
    """Compute memory-safe chunk sizes and rematerialization flags from a continuous memory budget.

    Scales smoothly with device memory (16 GB T4, 24 GB L4, 40 GB A100, 80-94 GB H100,
    141 GB H200, 192 GB B200+, or CPU host RAM), domain dimensions ``(nz, ny, nx)``,
    mode (``forward``, ``ddm``, ``hddm``, ``adjoint``, ``hvp``), and precision
    (``fp64``, ``mixed``). Explicit user overrides (non-``None``, non-``"auto"``)
    always take precedence.
    """
    hw = hardware if hardware is not None else detect_hardware()
    nz_i, ny_i, nx_i = max(1, int(nz)), max(1, int(ny)), max(1, int(nx))
    n_cells = nz_i * ny_i * nx_i
    mode_l = str(mode).strip().lower()
    prec_l = str(precision).strip().lower()
    is_rev = mode_l in ("adjoint", "hvp")

    prec_mult = 0.65 if prec_l == "mixed" else 1.0
    state_mult = _STATE_MODE_MULT.get(mode_l, 1.0)
    op_mult = _OP_MODE_MULT.get(mode_l, 1.0)

    if hw.platform == "gpu":
        total_mem_gb = hw.vram_gb if hw.vram_gb is not None else 24.0
        usable_mem_gb = _GPU_USABLE_FRAC * total_mem_gb
    else:
        total_mem_gb = hw.cpu_ram_gb if hw.cpu_ram_gb is not None else 16.0
        usable_mem_gb = _CPU_USABLE_FRAC * total_mem_gb

    base_state_gb = n_cells * _BASE_STATE_GB_PER_CELL_FP64 * prec_mult * state_mult
    work_budget_gb = max(1.0, usable_mem_gb - base_state_gb)
    op_budget_gb = _OP_BUDGET_FRAC * work_budget_gb
    eff_op_budget_gb = op_budget_gb / (op_mult * prec_mult)

    # Continuous operator chunk sizing with balanced scan tightening (minimizes lax.scan padding)
    raw_chem = eff_op_budget_gb / _CHEM_GB_PER_CELL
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

    # Reverse AD always enables rematerialization; forward modes enable it only under tight headroom
    tight_headroom = (hw.platform == "gpu") and (work_budget_gb < _REMAT_BUDGET_THRESHOLD_GB)
    d_ckpt_c = is_rev or tight_headroom
    d_ckpt_o = is_rev or tight_headroom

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

    return AutoChunkProfile(
        chem_chunk_size=_resolve_int_chunk(chem_chunk_size, d_chem, n_cells),
        aero_chunk_z=_resolve_int_chunk(aero_chunk_z, d_az, nz_i),
        phot_chunk_y=_resolve_int_chunk(phot_chunk_y, d_py, ny_i),
        cld_chunk_y=_resolve_int_chunk(cld_chunk_y, d_cy, ny_i),
        checkpoint_chunks=_resolve_bool(checkpoint_chunks, d_ckpt_c),
        checkpoint_operators=_resolve_bool(checkpoint_operators, d_ckpt_o),
        work_budget_gb=work_budget_gb,
        hardware=hw,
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
        f"chem={profile.chem_chunk_size}, aero_z={profile.aero_chunk_z}, "
        f"phot_y={profile.phot_chunk_y}, cld_y={profile.cld_chunk_y}, "
        f"ckpt_chunks={profile.checkpoint_chunks}, ckpt_ops={profile.checkpoint_operators}"
    )
