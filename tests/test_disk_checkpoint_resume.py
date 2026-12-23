"""Targeted tests for unified atomic disk checkpointing, forward reuse, mid-reverse resume, and CLI flags."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aero_data import AeroState
from cmaq_jax.driver_3d import (
    HourlyStepOutput,
    State3D,
    _atomic_write_json,
    _load_state3d_npz,
    _save_state3d_npz_atomic,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.stage import AbfluxState

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SimulatedInterrupt(RuntimeError):
    """Sentinel exception simulating mid-reverse preemption."""


def _load_runner_module():
    spec = importlib.util.spec_from_file_location(
        "run_12se1_gpu_ckpt_test", REPO_ROOT / "scripts" / "run_12se1_gpu.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_problem(n_hours: int = 3):
    """Build a compact synthetic 3D coupled problem exercising all State3D leaves."""
    jax.config.update("jax_enable_x64", True)
    nz, ny, nx, n_spc, n_nr, n_aero = 2, 2, 2, 4, 2, 3
    rng = np.random.default_rng(2026)

    conc0 = jnp.asarray(rng.uniform(0.05, 0.25, size=(nz, ny, nx, n_spc)), dtype=jnp.float64)
    ddep0 = jnp.asarray(rng.uniform(0.0, 0.01, size=(ny, nx, n_spc)), dtype=jnp.float64)
    xy_first0 = jnp.array([True, False], dtype=jnp.bool_)
    aero0 = AeroState(
        mass=jnp.asarray(rng.uniform(0.5, 4.0, size=(nz, ny, nx, n_aero, 3)), dtype=jnp.float64),
        num=jnp.asarray(rng.uniform(1.0e8, 5.0e8, size=(nz, ny, nx, 3)), dtype=jnp.float64),
        srf=jnp.asarray(rng.uniform(1.0e-5, 5.0e-5, size=(nz, ny, nx, 3)), dtype=jnp.float64),
    )
    nr0 = jnp.asarray(rng.uniform(0.01, 0.08, size=(nz, ny, nx, n_nr)), dtype=jnp.float64)
    aero_ddep0 = AeroState(
        mass=jnp.zeros((ny, nx, n_aero, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )
    nr_ddep0 = jnp.zeros((ny, nx, n_nr), dtype=jnp.float64)
    wdep0 = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64)
    nr_wdep0 = jnp.zeros((ny, nx, n_nr), dtype=jnp.float64)
    aero_wdep0 = AeroState(
        mass=jnp.zeros((ny, nx, n_aero, 3), dtype=jnp.float64),
        num=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
        srf=jnp.zeros((ny, nx, 3), dtype=jnp.float64),
    )
    hp_wdep0 = jnp.zeros((ny, nx), dtype=jnp.float64)
    abflux0 = AbfluxState(
        gamma1=jnp.asarray(rng.uniform(10.0, 50.0, size=(ny, nx)), dtype=jnp.float64),
        gamma2=jnp.asarray(rng.uniform(5.0, 25.0, size=(ny, nx)), dtype=jnp.float64),
        nh3_bidi_emis=jnp.zeros((ny, nx), dtype=jnp.float64),
        nh3_bidi_emis_ag=jnp.zeros((ny, nx), dtype=jnp.float64),
        nh3_bidi_emis_bio=jnp.zeros((ny, nx), dtype=jnp.float64),
    )

    state0 = State3D(
        conc=conc0,
        ddep=ddep0,
        xy_first=xy_first0,
        aero=aero0,
        nr_conc=nr0,
        aero_ddep=aero_ddep0,
        nr_ddep=nr_ddep0,
        wdep=wdep0,
        nr_wdep=nr_wdep0,
        aero_wdep=aero_wdep0,
        hp_wdep=hp_wdep0,
        abflux_state=abflux0,
    )

    state0_dot = State3D(
        conc=jnp.asarray(rng.normal(0.0, 1.0e-3, size=conc0.shape), dtype=jnp.float64),
        ddep=jnp.zeros_like(ddep0),
        xy_first=jnp.zeros_like(xy_first0),
        aero=AeroState(
            mass=jnp.asarray(rng.normal(0.0, 1.0e-2, size=aero0.mass.shape), dtype=jnp.float64),
            num=jnp.zeros_like(aero0.num),
            srf=jnp.zeros_like(aero0.srf),
        ),
        nr_conc=jnp.asarray(rng.normal(0.0, 1.0e-3, size=nr0.shape), dtype=jnp.float64),
        aero_ddep=jax.tree_util.tree_map(jnp.zeros_like, aero_ddep0),
        nr_ddep=jnp.zeros_like(nr_ddep0),
        wdep=jnp.zeros_like(wdep0),
        nr_wdep=jnp.zeros_like(nr_wdep0),
        aero_wdep=jax.tree_util.tree_map(jnp.zeros_like, aero_wdep0),
        hp_wdep=jnp.zeros_like(hp_wdep0),
        abflux_state=AbfluxState(
            gamma1=jnp.asarray(rng.normal(0.0, 1.0e-2, size=(ny, nx)), dtype=jnp.float64),
            gamma2=jnp.zeros((ny, nx), dtype=jnp.float64),
            nh3_bidi_emis=jnp.zeros((ny, nx), dtype=jnp.float64),
            nh3_bidi_emis_ag=jnp.zeros((ny, nx), dtype=jnp.float64),
            nh3_bidi_emis_bio=jnp.zeros((ny, nx), dtype=jnp.float64),
        ),
    )

    hour_inputs = [
        jnp.asarray([1.0 + 0.1 * h, 0.9 - 0.05 * h, 1.05 + 0.07 * h], dtype=jnp.float64)
        for h in range(n_hours)
    ]
    hour_input_dots = [
        jnp.asarray([0.2 - 0.05 * h, -0.15 + 0.08 * h, 0.12 + 0.03 * h], dtype=jnp.float64)
        for h in range(n_hours)
    ]
    hour_statics = [
        {
            "emis_gas": jnp.asarray(rng.uniform(1.0e-3, 5.0e-3, size=(ny, nx, n_spc)), dtype=jnp.float64),
            "emis_nr": jnp.asarray(rng.uniform(5.0e-4, 2.0e-3, size=(ny, nx, n_nr)), dtype=jnp.float64),
            "rain": jnp.asarray(rng.uniform(0.05, 0.25, size=(ny, nx)), dtype=jnp.float64),
            "k_mix": jnp.asarray(0.08 + 0.02 * h, dtype=jnp.float64),
        }
        for h in range(n_hours)
    ]
    hour_weights = [jnp.asarray(0.25 + 0.2 * h, dtype=jnp.float64) for h in range(n_hours)]

    def hour_step_fn(st: State3D, u: jax.Array, static_h: dict[str, jax.Array]) -> HourlyStepOutput:
        # Smooth nonlinear 3D coupling across gas, NR, aerosol, deposition, and abflux
        k_mix = static_h["k_mix"]
        c_mid = st.conc + k_mix * (jnp.roll(st.conc, 1, axis=2) - st.conc)
        # Nonlinear photochemistry-like cross terms (nontrivial 2nd derivatives)
        prod_0 = 0.35 * c_mid[..., 1] * c_mid[..., 2] - 0.15 * c_mid[..., 0] * c_mid[..., 1]
        c_next = c_mid.at[..., 0].add(prod_0)
        c_next = c_next.at[0].add(static_h["emis_gas"] * u[0])

        nr_next = st.nr_conc + 0.05 * (jnp.roll(st.nr_conc, 1, axis=1) - st.nr_conc)
        nr_next = nr_next.at[0].add(static_h["emis_nr"] * u[1])

        assert st.aero is not None
        so4_gain = 1.8 * c_next[..., 2] * (1.0 + 2.5 * nr_next[..., 0]) * u[2]
        aero_next = AeroState(
            mass=st.aero.mass.at[..., 0, 1].add(so4_gain),
            num=st.aero.num * (1.0 + 0.01 * u[2]),
            srf=st.aero.srf * (1.0 + 0.02 * u[2]),
        )

        ddep_inc = 0.03 * c_next[0]
        nr_ddep_inc = 0.02 * nr_next[0]
        assert st.aero_ddep is not None and st.nr_ddep is not None
        aero_ddep_inc = AeroState(
            mass=0.01 * aero_next.mass[0],
            num=0.01 * aero_next.num[0],
            srf=0.01 * aero_next.srf[0],
        )

        rain = static_h["rain"]
        wdep_inc = 0.04 * rain[..., None] * c_next[0]
        nr_wdep_inc = 0.03 * rain[..., None] * nr_next[0]
        aero_wdep_inc = AeroState(
            mass=0.02 * rain[..., None, None] * aero_next.mass[0],
            num=0.02 * rain[..., None] * aero_next.num[0],
            srf=0.02 * rain[..., None] * aero_next.srf[0],
        )
        hp_wdep_inc = 0.05 * rain * (1.0 + c_next[0, :, :, 0])

        assert st.abflux_state is not None
        bidi_inc = 1.0e-3 * st.abflux_state.gamma1 * (1.0 + u[1])
        abflux_next = AbfluxState(
            gamma1=st.abflux_state.gamma1 * 0.995 + 0.05 * nr_next[0, :, :, 0],
            gamma2=st.abflux_state.gamma2 * 0.998 + 0.01 * st.abflux_state.gamma1,
            nh3_bidi_emis=st.abflux_state.nh3_bidi_emis + bidi_inc,
            nh3_bidi_emis_ag=st.abflux_state.nh3_bidi_emis_ag + 0.6 * bidi_inc,
            nh3_bidi_emis_bio=st.abflux_state.nh3_bidi_emis_bio + 0.4 * bidi_inc,
        )

        assert st.wdep is not None and st.nr_wdep is not None and st.aero_wdep is not None and st.hp_wdep is not None
        st_end = State3D(
            conc=c_next,
            ddep=st.ddep + ddep_inc,
            xy_first=~st.xy_first,
            aero=aero_next,
            nr_conc=nr_next,
            aero_ddep=jax.tree_util.tree_map(lambda a, b: a + b, st.aero_ddep, aero_ddep_inc),
            nr_ddep=st.nr_ddep + nr_ddep_inc,
            wdep=st.wdep + wdep_inc,
            nr_wdep=st.nr_wdep + nr_wdep_inc,
            aero_wdep=jax.tree_util.tree_map(lambda a, b: a + b, st.aero_wdep, aero_wdep_inc),
            hp_wdep=st.hp_wdep + hp_wdep_inc,
            abflux_state=abflux_next,
        )
        return HourlyStepOutput(
            state_end=st_end,
            aconc=0.5 * (st.conc + c_next),
            nr_aconc=0.5 * (st.nr_conc + nr_next),
            aero_aconc=jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), st.aero, aero_next),
            ddep_hour=ddep_inc,
            nr_ddep_hour=nr_ddep_inc,
            aero_ddep_hour=aero_ddep_inc,
            wdep_hour=wdep_inc,
            nr_wdep_hour=nr_wdep_inc,
            aero_wdep_hour=aero_wdep_inc,
            hp_wdep_hour=hp_wdep_inc,
            nh3_bidi_emis_hour=bidi_inc,
            nh3_bidi_emis_ag_hour=0.6 * bidi_inc,
            nh3_bidi_emis_bio_hour=0.4 * bidi_inc,
        )

    def hour_loss_fn(out: HourlyStepOutput, w_h: jax.Array) -> jax.Array:
        assert out.aero_aconc is not None and out.wdep_hour is not None and out.hp_wdep_hour is not None
        c_term = jnp.sum(out.aconc[0, :, :, 0] ** 2)
        a_term = jnp.sum(out.aero_aconc.mass[0, :, :, 0, 1] ** 2)
        w_term = jnp.sum(out.wdep_hour[:, :, 0]) + jnp.sum(out.hp_wdep_hour)
        return w_h * (2.5 * c_term + 0.4 * a_term + 0.1 * w_term)

    def terminal_loss_fn(st_fin: State3D) -> jax.Array:
        assert st_fin.aero is not None and st_fin.abflux_state is not None
        return (
            1.5 * jnp.sum(st_fin.conc[0, :, :, 0])
            + 0.25 * jnp.sum(st_fin.aero.mass[0, :, :, 0, 1] ** 2)
            + 0.05 * jnp.sum(st_fin.abflux_state.nh3_bidi_emis)
        )

    return (
        state0,
        state0_dot,
        hour_inputs,
        hour_input_dots,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    )


def _assert_tree_bit_equal(actual, expected) -> None:
    actual_leaves, actual_def = jax.tree_util.tree_flatten(actual)
    expected_leaves, expected_def = jax.tree_util.tree_flatten(expected)
    assert actual_def == expected_def
    for a, e in zip(actual_leaves, expected_leaves):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(e))


def test_state3d_atomic_npz_roundtrip_all_leaves(tmp_path: Path) -> None:
    """`_save_state3d_npz_atomic` / `_load_state3d_npz` round-trip all 12 State3D leaves bit-for-bit."""
    state0, *_ = _make_synthetic_problem(n_hours=3)
    ckpt_file = tmp_path / "fwd_state_h0000.npz"
    _save_state3d_npz_atomic(ckpt_file, state0)
    loaded = _load_state3d_npz(ckpt_file, to_device=True)
    _assert_tree_bit_equal(loaded, state0)

    # Also verify optional-None State3D leaves remain None on round-trip
    minimal = State3D(conc=state0.conc, ddep=state0.ddep, xy_first=state0.xy_first)
    min_file = tmp_path / "fwd_state_minimal.npz"
    _save_state3d_npz_atomic(min_file, minimal)
    loaded_min = _load_state3d_npz(min_file, to_device=True)
    _assert_tree_bit_equal(loaded_min, minimal)
    assert loaded_min.aero is None and loaded_min.wdep is None and loaded_min.abflux_state is None


def test_adjoint_disk_checkpoint_and_reuse_forward_bit_exact(tmp_path: Path) -> None:
    """Disk-checkpointed and forward-reused `run_hourly_adjoint` match in-memory bit-for-bit."""
    n_hours = 3
    (
        state0,
        _,
        hour_inputs,
        _,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    meta = {
        "aqchem_smooth_ph": True,
        "mech": "cb6r5_ae7_aq",
        "isorropia_reverse_bugfix": False,
        "enable_sfc_hono": False,
        "enable_cldproc": True,
        "enable_pvo3": False,
    }

    # 1. In-memory reference
    ref = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
    )

    # 2. Disk-checkpointed run (streams fwd_state_h0000..0003 + rev_* to disk)
    ckpt_dir = tmp_path / "adj_ckpt"
    disk_res = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=ckpt_dir,
        reverse_checkpoint_every=1,
        checkpoint_meta=meta,
    )

    for h in range(n_hours + 1):
        assert (ckpt_dir / f"fwd_state_h{h:04d}.npz").is_file()
    for h in range(n_hours):
        assert (ckpt_dir / f"rev_grad_h{h:04d}.npz").is_file()
        assert (ckpt_dir / f"rev_state_bar_h{h:04d}.npz").is_file()
    assert (ckpt_dir / "checkpoint_meta.json").is_file()

    np.testing.assert_array_equal(np.asarray(disk_res.loss), np.asarray(ref.loss))
    _assert_tree_bit_equal(disk_res.state0_grad, ref.state0_grad)
    _assert_tree_bit_equal(disk_res.state_final, ref.state_final)
    for h in range(n_hours):
        np.testing.assert_array_equal(np.asarray(disk_res.hour_grads[h]), np.asarray(ref.hour_grads[h]))

    # 3. Reuse saved fwd_state_h*.npz via reuse_forward_dir (JIT) -> 0 forward static calls & bit-exact match
    jit_static_order: list[int] = []
    reuse_jit_res = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=lambda h: (jit_static_order.append(h), hour_statics[h])[1],
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=True,
        reuse_forward_dir=ckpt_dir,
        checkpoint_meta=meta,
    )
    assert jit_static_order == [2, 1, 0]
    np.testing.assert_array_equal(np.asarray(reuse_jit_res.loss), np.asarray(ref.loss))
    _assert_tree_bit_equal(reuse_jit_res.state0_grad, ref.state0_grad)
    _assert_tree_bit_equal(reuse_jit_res.state_final, ref.state_final)
    for h in range(n_hours):
        np.testing.assert_array_equal(np.asarray(reuse_jit_res.hour_grads[h]), np.asarray(ref.hour_grads[h]))

    # 4. Eager (jit_hour=False) forward-call counter verification: fwd_call_count["fwd"] == 0
    ckpt_dir_eager = tmp_path / "adj_ckpt_eager"
    ref_eager = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        checkpoint_dir=ckpt_dir_eager,
        checkpoint_meta=meta,
    )
    fwd_call_count = {"fwd": 0, "bwd": 0}
    static_call_order: list[int] = []

    def _counting_step(st: State3D, u: jax.Array, static_h: dict[str, jax.Array]) -> HourlyStepOutput:
        # In eager mode (jit_hour=False), forward passes concrete arrays while value_and_grad passes Tracers
        if isinstance(st.conc, jax.core.Tracer):
            fwd_call_count["bwd"] += 1
        else:
            fwd_call_count["fwd"] += 1
        return hour_step_fn(st, u, static_h)

    def _counting_static(h: int):
        static_call_order.append(h)
        return hour_statics[h]

    reuse_res = run_hourly_adjoint(
        _counting_step,
        state0,
        hour_inputs,
        n_hours,
        hour_static=_counting_static,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        reuse_forward_dir=ckpt_dir_eager,
        checkpoint_meta=meta,
    )
    assert fwd_call_count["fwd"] == 0
    assert fwd_call_count["bwd"] == n_hours
    assert static_call_order == [2, 1, 0]
    np.testing.assert_array_equal(np.asarray(reuse_res.loss), np.asarray(ref_eager.loss))
    _assert_tree_bit_equal(reuse_res.state0_grad, ref_eager.state0_grad)
    _assert_tree_bit_equal(reuse_res.state_final, ref_eager.state_final)
    for h in range(n_hours):
        np.testing.assert_array_equal(np.asarray(reuse_res.hour_grads[h]), np.asarray(ref_eager.hour_grads[h]))


@pytest.mark.parametrize("rev_ckpt_every", [1, 2])
def test_adjoint_mid_reverse_interrupt_and_resume_bit_exact(tmp_path: Path, rev_ckpt_every: int) -> None:
    """Interrupted mid-reverse `run_hourly_adjoint` resumes cleanly and matches uninterrupted run bit-for-bit."""
    n_hours = 3
    (
        state0,
        _,
        hour_inputs,
        _,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    meta = {"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"}
    ref = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
    )

    ckpt_dir = tmp_path / f"adj_resume_k{rev_ckpt_every}"
    calls_attempt1: list[int] = []

    def _interrupting_static(h: int):
        calls_attempt1.append(h)
        # Forward calls: [0, 1, 2]; reverse calls: [2, 1, 0]. Crash right before reverse h=0!
        if len(calls_attempt1) == 6 and h == 0:
            raise _SimulatedInterrupt("Simulated GPU preemption before final reverse hour 0")
        return hour_statics[h]

    with pytest.raises(_SimulatedInterrupt):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=_interrupting_static,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=ckpt_dir,
            reverse_checkpoint_every=rev_ckpt_every,
            checkpoint_meta=meta,
        )

    # Reverse hour 1 completed (rev_done=2, divisible by both 1 and 2!) so h=1 checkpoint must exist
    assert (ckpt_dir / "rev_state_bar_h0001.npz").is_file()
    assert (ckpt_dir / "rev_grad_h0002.npz").is_file()
    assert (ckpt_dir / "rev_grad_h0001.npz").is_file()
    assert not (ckpt_dir / "rev_state_bar_h0000.npz").is_file()
    with np.load(ckpt_dir / "rev_state_bar_h0001.npz") as carry:
        assert "loss_accum" in carry

    # Resume: must skip forward AND skip reverse hours 2, 1 (only fetch hour 0!)
    calls_attempt2: list[int] = []
    resumed = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=lambda h: (calls_attempt2.append(h), hour_statics[h])[1],
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=ckpt_dir,
        reverse_checkpoint_every=rev_ckpt_every,
        resume=True,
        checkpoint_meta=meta,
    )

    assert calls_attempt2 == [0]
    np.testing.assert_array_equal(np.asarray(resumed.loss), np.asarray(ref.loss))
    _assert_tree_bit_equal(resumed.state0_grad, ref.state0_grad)
    _assert_tree_bit_equal(resumed.state_final, ref.state_final)
    for h in range(n_hours):
        np.testing.assert_array_equal(np.asarray(resumed.hour_grads[h]), np.asarray(ref.hour_grads[h]))


def test_hvp_mid_reverse_interrupt_and_resume_bit_exact(tmp_path: Path) -> None:
    """Interrupted mid-reverse `run_hourly_hvp` resumes cleanly and matches uninterrupted run bit-for-bit."""
    n_hours = 3
    (
        state0,
        state0_dot,
        hour_inputs,
        hour_input_dots,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    meta = {"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"}
    ref = run_hourly_hvp(
        hour_step_fn,
        state0,
        state0_dot,
        hour_inputs,
        hour_input_dots,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
    )

    ckpt_dir = tmp_path / "hvp_resume"
    calls_attempt1: list[int] = []

    def _interrupting_static(h: int):
        calls_attempt1.append(h)
        # Forward: [0, 1, 2]; reverse: [2, 1, 0]. Crash right before reverse h=0!
        if len(calls_attempt1) == 6 and h == 0:
            raise _SimulatedInterrupt("Simulated preemption during HVP reverse")
        return hour_statics[h]

    with pytest.raises(_SimulatedInterrupt):
        run_hourly_hvp(
            hour_step_fn,
            state0,
            state0_dot,
            hour_inputs,
            hour_input_dots,
            n_hours,
            hour_static=_interrupting_static,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=ckpt_dir,
            reverse_checkpoint_every=1,
            checkpoint_meta=meta,
        )

    for h in range(n_hours + 1):
        assert (ckpt_dir / f"fwd_state_h{h:04d}.npz").is_file()
        assert (ckpt_dir / f"fwd_state_dot_h{h:04d}.npz").is_file()
    assert (ckpt_dir / "rev_state_bar_h0001.npz").is_file()
    assert (ckpt_dir / "rev_state_bar_dot_h0001.npz").is_file()
    assert (ckpt_dir / "rev_grad_h0001.npz").is_file()
    assert (ckpt_dir / "rev_hvp_h0001.npz").is_file()
    assert not (ckpt_dir / "rev_state_bar_h0000.npz").is_file()

    calls_attempt2: list[int] = []
    resumed = run_hourly_hvp(
        hour_step_fn,
        state0,
        state0_dot,
        hour_inputs,
        hour_input_dots,
        n_hours,
        hour_static=lambda h: (calls_attempt2.append(h), hour_statics[h])[1],
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=ckpt_dir,
        reverse_checkpoint_every=1,
        resume=True,
        checkpoint_meta=meta,
    )

    assert calls_attempt2 == [0]
    np.testing.assert_array_equal(np.asarray(resumed.loss), np.asarray(ref.loss))
    np.testing.assert_array_equal(np.asarray(resumed.loss_dot), np.asarray(ref.loss_dot))
    _assert_tree_bit_equal(resumed.state0_grad, ref.state0_grad)
    _assert_tree_bit_equal(resumed.state0_hvp, ref.state0_hvp)
    _assert_tree_bit_equal(resumed.state_final, ref.state_final)
    _assert_tree_bit_equal(resumed.state_final_dot, ref.state_final_dot)
    for h in range(n_hours):
        np.testing.assert_array_equal(np.asarray(resumed.hour_grads[h]), np.asarray(ref.hour_grads[h]))
        np.testing.assert_array_equal(np.asarray(resumed.hour_hvps[h]), np.asarray(ref.hour_hvps[h]))


def test_checkpoint_meta_aqchem_smooth_ph_mismatch_raises(tmp_path: Path) -> None:
    """Mismatched `aqchem_smooth_ph` (or `n_hours`) in `checkpoint_meta.json` raises `ValueError`."""
    n_hours = 3
    (
        state0,
        state0_dot,
        hour_inputs,
        hour_input_dots,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    fwd_dir = tmp_path / "fwd_false_ph"
    # Produce valid forward checkpoints recorded with aqchem_smooth_ph=False
    run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=fwd_dir,
        checkpoint_meta={"aqchem_smooth_ph": False, "mech": "cb6r5_ae7_aq"},
    )

    meta_disk = json.loads((fwd_dir / "checkpoint_meta.json").read_text())
    assert meta_disk["aqchem_smooth_ph"] is False
    assert meta_disk["n_hours"] == n_hours

    # Reusing with aqchem_smooth_ph=True must raise ValueError
    with pytest.raises(ValueError, match="aqchem_smooth_ph"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"},
        )

    # Resuming with aqchem_smooth_ph=True must also raise ValueError
    with pytest.raises(ValueError, match="aqchem_smooth_ph"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=fwd_dir,
            resume=True,
            checkpoint_meta={"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"},
        )

    # Resuming HVP with mismatched aqchem_smooth_ph must raise ValueError
    hvp_dir = tmp_path / "hvp_mismatch"
    _atomic_write_json(
        hvp_dir / "checkpoint_meta.json",
        {"aqchem_smooth_ph": False, "mech": "cb6r5_ae7_aq", "n_hours": n_hours},
    )
    with pytest.raises(ValueError, match="aqchem_smooth_ph"):
        run_hourly_hvp(
            hour_step_fn,
            state0,
            state0_dot,
            hour_inputs,
            hour_input_dots,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=hvp_dir,
            resume=True,
            checkpoint_meta={"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"},
        )

    # Explicit opt-in allow_checkpoint_mismatch=True warns instead of raising
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_override = run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            reuse_forward_dir=fwd_dir,
            checkpoint_meta={"aqchem_smooth_ph": True, "mech": "cb6r5_ae7_aq"},
            allow_checkpoint_mismatch=True,
        )
    assert any("aqchem_smooth_ph" in str(w.message) for w in caught)
    assert np.isfinite(float(res_override.loss))


def test_cli_checkpoint_and_aqchem_smooth_ph_parser_flags() -> None:
    """Verify new CLI flags in `scripts/run_12se1_gpu.py` parse with expected defaults and choices."""
    runner_mod = _load_runner_module()
    parser = runner_mod.build_arg_parser()

    args_default = parser.parse_args([])
    assert args_default.aqchem_smooth_ph == "auto"
    assert args_default.save_forward_checkpoints is None
    assert args_default.checkpoint_dir is None
    assert args_default.reuse_forward_dir is None
    assert args_default.reverse_checkpoint_every == 1
    assert args_default.resume is False
    assert args_default.allow_checkpoint_mismatch is False

    args_explicit = parser.parse_args(
        [
            "--mode", "adjoint",
            "--aqchem-smooth-ph", "true",
            "--checkpoint-dir", "/tmp/ckpt",
            "--reuse-forward-dir", "/tmp/fwd",
            "--reverse-checkpoint-every", "4",
            "--resume",
            "--allow-checkpoint-mismatch",
        ]
    )
    assert args_explicit.aqchem_smooth_ph == "true"
    assert args_explicit.checkpoint_dir == Path("/tmp/ckpt")
    assert args_explicit.reuse_forward_dir == Path("/tmp/fwd")
    assert args_explicit.reverse_checkpoint_every == 4
    assert args_explicit.resume is True
    assert args_explicit.allow_checkpoint_mismatch is True


def test_resume_rejects_missing_or_changed_experiment_metadata(tmp_path: Path) -> None:
    """Resume must reject missing or modified experiment identity keys, while forward reuse ignores reverse-only keys."""
    n_hours = 2
    (
        state0,
        state0_dot,
        hour_inputs,
        hour_tangents,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    ckpt_dir = tmp_path / "adj_meta_strict"
    base_meta = {
        "mech": "cb6r5_ae7_aq",
        "mode": "adjoint",
        "objective": "o3_mean",
        "ctrl_species": ["NO", "NO2"],
        "state0_fingerprint": "aaa",
    }
    run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=ckpt_dir,
        checkpoint_meta=base_meta,
    )

    # Missing key in existing checkpoint_meta.json must fail on resume
    with pytest.raises(ValueError, match="missing in checkpoint"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_meta={**base_meta, "receptor": {"name": "atlanta"}},
        )

    # Changed objective must fail on resume
    with pytest.raises(ValueError, match="objective"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_meta={**base_meta, "objective": "pm25_mean"},
        )

    # Forward-state reuse ignores reverse-only keys (e.g., objective/receptor/ctrl_species)
    reused = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        reuse_forward_dir=ckpt_dir,
        checkpoint_meta={
            "mech": "cb6r5_ae7_aq",
            "state0_fingerprint": "aaa",
            "mode": "adjoint",
            "objective": "pm25_mean",
            "receptor": {"name": "atlanta"},
            "ctrl_species": ["SO2"],
        },
    )
    assert np.isfinite(float(reused.loss))

    # HVP resume rejects changed tangent_fingerprint
    hvp_dir = tmp_path / "hvp_meta_strict"
    hvp_meta = {
        "mech": "cb6r5_ae7_aq",
        "mode": "hvp",
        "tangent_fingerprint": "fp_v1",
        "state0_tangent_fingerprint": "s0_v1",
    }
    run_hourly_hvp(
        hour_step_fn,
        state0,
        state0_dot,
        hour_inputs,
        hour_tangents,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        checkpoint_dir=hvp_dir,
        checkpoint_meta=hvp_meta,
    )
    with pytest.raises(ValueError, match="tangent_fingerprint"):
        run_hourly_hvp(
            hour_step_fn,
            state0,
            state0_dot,
            hour_inputs,
            hour_tangents,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            checkpoint_dir=hvp_dir,
            resume=True,
            checkpoint_meta={**hvp_meta, "tangent_fingerprint": "fp_v2"},
        )


def test_init_state_metadata_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    """`save_init_state_bundle` stores optional JSON metadata; legacy files without it return `{}`."""
    from cmaq_jax.io_cmaq import load_init_state_metadata, save_init_state_bundle

    st = State3D(
        conc=jnp.ones((2, 2, 2, 3), dtype=jnp.float64),
        ddep=jnp.zeros((2, 2, 3), dtype=jnp.float64),
        xy_first=jnp.asarray(True),
    )
    meta_file = tmp_path / "restart_hour_0015.npz"
    save_init_state_bundle(
        meta_file,
        st,
        dtype=np.float64,
        metadata={"restart_hour": 15, "mech": "cb6r5_ae7_aq", "grid_shape": [2, 2, 2]},
    )
    loaded_meta = load_init_state_metadata(meta_file)
    assert loaded_meta == {"restart_hour": 15, "mech": "cb6r5_ae7_aq", "grid_shape": [2, 2, 2]}

    legacy_file = tmp_path / "legacy_init.npz"
    save_init_state_bundle(legacy_file, st, dtype=np.float32)
    assert load_init_state_metadata(legacy_file) == {}


def test_hourly_bundle_loader_enforces_contiguous_hours(tmp_path: Path) -> None:
    """`HourlyBundleLoader` rejects non-contiguous hour indices (e.g. hour_0000 + hour_0017)."""
    from cmaq_jax.driver_3d import Grid3D
    from cmaq_jax.io_cmaq import HourlyBundleLoader, save_grid_bundle, save_init_state_bundle

    bdir = tmp_path / "bundle_bad_hours"
    (bdir / "hourly").mkdir(parents=True)
    nz, ny, nx, n_spc = 2, 2, 2, 3
    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64),
        msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
    )
    st = State3D(
        conc=jnp.ones((nz, ny, nx, n_spc), dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.asarray(True),
    )
    save_grid_bundle(bdir / "grid.npz", grid)
    save_init_state_bundle(bdir / "init_state.npz", st)

    for h in (0, 17):
        np.savez(
            bdir / "hourly" / f"hour_{h:04d}.npz",
            temp=np.full((nz, ny, nx), 298.15, dtype=np.float32),
            emis_idx=np.array([0], dtype=np.int32),
            emis_vals=np.zeros((ny, nx, 1), dtype=np.float32),
        )

    with pytest.raises(ValueError, match="Non-contiguous hourly bundle indices"):
        HourlyBundleLoader(bdir, n_spc=n_spc, prefetch=False)


def test_evaluate_12se1_explicit_hour_indices_and_deposition_nan_count(tmp_path: Path) -> None:
    """`evaluate_12se1` parses explicit hour indices and counts NaNs in deposition arrays."""
    import importlib.util

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_12se1.py"
    spec = importlib.util.spec_from_file_location("evaluate_12se1_test_mod", eval_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    jax_dir = tmp_path / "jax_out"
    jax_dir.mkdir()
    for h in (15, 16):
        ddep = np.zeros((2, 2, 2), dtype=np.float64)
        if h == 16:
            ddep[0, 0, 0] = np.nan
        np.savez(
            jax_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_species=np.array(["O3", "NO2"]),
            gas_aconc=np.full((1, 2, 2, 2), 0.04, dtype=np.float64),
            ddep=ddep,
        )

    files, hours = eval_mod._parse_hour_files(jax_dir)
    assert hours == [15, 16]
    assert [f.name for f in files] == ["aconc_aelmo_hour_0015.npz", "aconc_aelmo_hour_0016.npz"]

    ref_dir = tmp_path / "empty_ref"
    ref_dir.mkdir()
    out_dir = tmp_path / "eval_out"
    eval_cfg = tmp_path / "eval_cfg.json"
    eval_cfg.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(out_dir),
                "no_plots": True,
                "allow_constant_rho1": True,
            }
        ),
        encoding="utf-8",
    )
    summary = eval_mod.main([str(eval_cfg)])
    assert summary["hours"] == [15, 16]
    assert summary["non_finite_count"] == 1


def test_resume_and_reuse_reject_missing_checkpoint_meta_file(tmp_path: Path) -> None:
    """Missing ``checkpoint_meta.json`` with existing checkpoints raises ``ValueError`` unless overridden."""
    n_hours = 2
    (
        state0,
        state0_dot,
        hour_inputs,
        hour_tangents,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    adj_dir = tmp_path / "adj_missing_meta"
    meta = {"mech": "cb6r5_ae7_aq", "mode": "adjoint", "objective": "o3"}
    run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        checkpoint_dir=adj_dir,
        checkpoint_meta=meta,
    )
    meta_file = adj_dir / "checkpoint_meta.json"
    meta_file.unlink()

    # Resuming with stale .npz files and missing checkpoint_meta.json must fail and NOT stamp new metadata
    with pytest.raises(ValueError, match="Missing checkpoint metadata file"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            checkpoint_dir=adj_dir,
            resume=True,
            checkpoint_meta={**meta, "objective": "pm25"},
        )
    assert not meta_file.exists()

    # Forward-state reuse without checkpoint_meta.json must also fail unless overridden
    with pytest.raises(ValueError, match="Missing checkpoint metadata file"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            reuse_forward_dir=adj_dir,
            checkpoint_meta=meta,
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reused = run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            reuse_forward_dir=adj_dir,
            checkpoint_meta=meta,
            allow_checkpoint_mismatch=True,
        )
    assert any("Missing checkpoint metadata file" in str(w.message) for w in caught)
    assert np.isfinite(float(reused.loss))

    with warnings.catch_warnings(record=True) as caught_res:
        warnings.simplefilter("always")
        resumed = run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            checkpoint_dir=adj_dir,
            resume=True,
            checkpoint_meta=meta,
            allow_checkpoint_mismatch=True,
        )
    assert any("Missing checkpoint metadata file" in str(w.message) for w in caught_res)
    assert np.isfinite(float(resumed.loss))
    assert meta_file.is_file()

    # Fresh empty directory with resume=True (no .npz files, no metadata) must succeed idempotently
    fresh_dir = tmp_path / "fresh_resume_empty"
    fresh_res = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        checkpoint_dir=fresh_dir,
        resume=True,
        checkpoint_meta=meta,
    )
    assert np.isfinite(float(fresh_res.loss))
    assert (fresh_dir / "checkpoint_meta.json").is_file()

    # Same missing-metadata rejection for HVP resume
    hvp_dir = tmp_path / "hvp_missing_meta"
    hvp_meta = {"mech": "cb6r5_ae7_aq", "mode": "hvp", "tangent_fingerprint": "fp1"}
    run_hourly_hvp(
        hour_step_fn,
        state0,
        state0_dot,
        hour_inputs,
        hour_tangents,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        checkpoint_dir=hvp_dir,
        checkpoint_meta=hvp_meta,
    )
    (hvp_dir / "checkpoint_meta.json").unlink()
    with pytest.raises(ValueError, match="Missing checkpoint metadata file"):
        run_hourly_hvp(
            hour_step_fn,
            state0,
            state0_dot,
            hour_inputs,
            hour_tangents,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            checkpoint_dir=hvp_dir,
            resume=True,
            checkpoint_meta=hvp_meta,
        )
    assert not (hvp_dir / "checkpoint_meta.json").exists()


def test_vertical_weights_fingerprint_and_forward_reuse_separation(tmp_path: Path) -> None:
    """Different ``--vertical-weights`` of identical shape produce distinct fingerprints, rejected on resume and ignored on forward reuse."""
    runner_mod = _load_runner_module()
    vw1, meta1 = runner_mod._parse_vertical_weights(None, "1.0,0.0", 2, 2, 2)
    vw2, meta2 = runner_mod._parse_vertical_weights(None, "0.0,1.0", 2, 2, 2)
    assert meta1 == meta2 == {"mode": "weights", "shape": [2]}
    fp1 = runner_mod._fingerprint_arrays([vw1])
    fp2 = runner_mod._fingerprint_arrays([vw2])
    assert fp1 != fp2

    n_hours = 2
    (
        state0,
        _,
        hour_inputs,
        _,
        hour_statics,
        hour_weights,
        hour_step_fn,
        hour_loss_fn,
        terminal_loss_fn,
    ) = _make_synthetic_problem(n_hours=n_hours)

    ckpt_dir = tmp_path / "adj_vw_fp"
    base_meta = {
        "mech": "cb6r5_ae7_aq",
        "mode": "adjoint",
        "vertical": meta1,
        "vertical_weights_fingerprint": fp1,
    }
    run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        checkpoint_dir=ckpt_dir,
        checkpoint_meta=base_meta,
    )

    with pytest.raises(ValueError, match="vertical_weights_fingerprint"):
        run_hourly_adjoint(
            hour_step_fn,
            state0,
            hour_inputs,
            n_hours,
            hour_static=hour_statics,
            hour_loss_fn=hour_loss_fn,
            hour_loss_aux=hour_weights,
            terminal_loss_fn=terminal_loss_fn,
            jit_hour=False,
            checkpoint_dir=ckpt_dir,
            resume=True,
            checkpoint_meta={**base_meta, "vertical_weights_fingerprint": fp2},
        )

    reused = run_hourly_adjoint(
        hour_step_fn,
        state0,
        hour_inputs,
        n_hours,
        hour_static=hour_statics,
        hour_loss_fn=hour_loss_fn,
        hour_loss_aux=hour_weights,
        terminal_loss_fn=terminal_loss_fn,
        jit_hour=False,
        reuse_forward_dir=ckpt_dir,
        checkpoint_meta={**base_meta, "vertical_weights_fingerprint": fp2},
    )
    assert np.isfinite(float(reused.loss))


def test_hourly_bundle_loader_validates_filenames_shapes_and_emis_idx(tmp_path: Path) -> None:
    """`HourlyBundleLoader` rejects bad filenames, duplicate indices, 3D shape mismatch, and out-of-range `emis_idx`."""
    from cmaq_jax.driver_3d import Grid3D
    from cmaq_jax.io_cmaq import HourlyBundleLoader, save_grid_bundle, save_init_state_bundle

    nz, ny, nx, n_spc = 2, 2, 2, 3

    def _make_bundle(name: str, files: list[str], *, temp_shape=(nz, ny, nx), emis_idx=(0,)) -> Path:
        bdir = tmp_path / name
        (bdir / "hourly").mkdir(parents=True)
        grid = Grid3D(
            dx1=12000.0,
            dx2=12000.0,
            x3face=jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64),
            msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
        )
        st = State3D(
            conc=jnp.ones((nz, ny, nx, n_spc), dtype=jnp.float64),
            ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
            xy_first=jnp.asarray(True),
        )
        save_grid_bundle(bdir / "grid.npz", grid)
        save_init_state_bundle(bdir / "init_state.npz", st)
        for fname in files:
            np.savez(
                bdir / "hourly" / fname,
                temp=np.full(temp_shape, 298.15, dtype=np.float32),
                emis_idx=np.array(emis_idx, dtype=np.int32),
                emis_vals=np.zeros((ny, nx, len(emis_idx)), dtype=np.float32),
            )
        return bdir

    with pytest.raises(ValueError, match="Invalid hourly bundle filename"):
        HourlyBundleLoader(_make_bundle("bad_name", ["hour_bad.npz"]), n_spc=n_spc, prefetch=False)

    with pytest.raises(ValueError, match="Duplicate hourly bundle index"):
        HourlyBundleLoader(
            _make_bundle("dup_idx", ["hour_0.npz", "hour_0000.npz"]), n_spc=n_spc, prefetch=False
        )

    with pytest.raises(ValueError, match="Grid shape mismatch"):
        HourlyBundleLoader(
            _make_bundle("bad_shape", ["hour_0000.npz"], temp_shape=(nz + 1, ny, nx)),
            n_spc=n_spc,
            prefetch=False,
        )

    with pytest.raises(ValueError, match="Emission species index out of range"):
        HourlyBundleLoader(
            _make_bundle("bad_emis_hi", ["hour_0000.npz"], emis_idx=(n_spc,)),
            n_spc=n_spc,
            prefetch=False,
        )

    with pytest.raises(ValueError, match="Emission species index out of range"):
        HourlyBundleLoader(
            _make_bundle("bad_emis_lo", ["hour_0000.npz"], emis_idx=(-1,)),
            n_spc=n_spc,
            prefetch=False,
        )


def test_runner_resume_from_metadata_validation_and_hour_duration_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`run_12se1_gpu.py` validates restart metadata, records `hour_duration_*`, and fingerprints `vertical_weights`."""
    from cmaq_jax.box import CB6r5Model
    from cmaq_jax.driver_3d import Grid3D, HadvBcon, HourlyAdjointResult, Met3D
    from cmaq_jax.io_cmaq import (
        load_init_state_metadata,
        save_grid_bundle,
        save_hourly_met_bundle,
        save_init_state_bundle,
    )

    runner_mod = _load_runner_module()
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    nz, ny, nx = 2, 2, 2
    n_spc = model.mech.n_species
    n_phot = len(model.mech.photab)

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.linspace(1.0, 0.0, nz + 1, dtype=jnp.float64),
        msfd2=jnp.ones((ny + 1, nx + 1), dtype=jnp.float64),
    )
    st0 = State3D(
        conc=jnp.full((nz, ny, nx, n_spc), 1.0e-3, dtype=jnp.float64),
        ddep=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        xy_first=jnp.asarray(True),
    )
    bcon = HadvBcon(
        west=jnp.zeros((nz, ny, n_spc), dtype=jnp.float64),
        east=jnp.zeros((nz, ny, n_spc), dtype=jnp.float64),
        south=jnp.zeros((nz, nx, n_spc), dtype=jnp.float64),
        north=jnp.zeros((nz, nx, n_spc), dtype=jnp.float64),
        rhoj_west=jnp.ones((nz, ny), dtype=jnp.float64),
        rhoj_east=jnp.ones((nz, ny), dtype=jnp.float64),
        rhoj_south=jnp.ones((nz, nx), dtype=jnp.float64),
        rhoj_north=jnp.ones((nz, nx), dtype=jnp.float64),
    )
    met = Met3D(
        rhoj=jnp.ones((nz, ny, nx), dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=bcon,
        zf=jnp.linspace(1000.0, 2000.0, nz, dtype=jnp.float64)[:, None, None]
        * jnp.ones((1, ny, nx), dtype=jnp.float64),
        zh=jnp.linspace(500.0, 1500.0, nz, dtype=jnp.float64)[:, None, None]
        * jnp.ones((1, ny, nx), dtype=jnp.float64),
        kz=jnp.zeros((nz - 1, ny, nx), dtype=jnp.float64),
        pbl=jnp.full((ny, nx), 1000.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -5.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 298.15, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 1.5e4, dtype=jnp.float64),
        rj=jnp.zeros((nz, ny, nx, n_phot), dtype=jnp.float64),
        het=jnp.zeros((nz, ny, nx, 2), dtype=jnp.float64),
        seawater=jnp.zeros((ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        airdens=jnp.full((nz, ny, nx), 1.18, dtype=jnp.float64),
    )

    bundle_dir = tmp_path / "mini_bundle"
    (bundle_dir / "hourly").mkdir(parents=True)
    save_grid_bundle(bundle_dir / "grid.npz", grid, mech_name="cb6r5_ae7_aq")
    save_init_state_bundle(bundle_dir / "init_state.npz", st0)
    save_hourly_met_bundle(bundle_dir / "hourly" / "hour_0000.npz", met)
    save_hourly_met_bundle(bundle_dir / "hourly" / "hour_0001.npz", met)

    def _stub_run_3d_hour(_rtab, _ktab, state_in, _met_s, _grid, **_kwargs):
        return HourlyStepOutput(
            state_end=state_in,
            aconc=state_in.conc,
            nr_aconc=None,
            aero_aconc=None,
            ddep_hour=state_in.ddep,
            nr_ddep_hour=None,
            aero_ddep_hour=None,
        )

    monkeypatch.setattr(runner_mod, "run_3d_hour", _stub_run_3d_hour)

    def _wcfg(name: str, payload: dict[str, object]) -> str:
        p = tmp_path / name
        p.write_text(json.dumps(payload), encoding="utf-8")
        return str(p)

    # 1) Forward run with dt_sec * steps_per_hour != 3600 emits warning, records summary fields, and writes restart metadata
    fwd_out = tmp_path / "fwd_out"
    summary = runner_mod.main(
        [
            _wcfg(
                "fwd.json",
                {
                    "bundle_dir": str(bundle_dir),
                    "output_dir": str(fwd_out),
                    "mode": "forward",
                    "hours": 1,
                    "steps_per_hour": 2,
                    "dt_sec": 60,
                    "disable_aero": True,
                    "no_prefetch": True,
                },
            )
        ]
    )
    out_txt = capsys.readouterr().out
    assert "dt_sec * steps_per_hour = 60.0 * 2 = 120.000s != 3600s" in out_txt
    assert summary["hour_duration_s"] == pytest.approx(120.0)
    assert summary["hour_duration_mismatch"] is True
    saved_summary = json.loads((fwd_out / "run_summary.json").read_text())
    assert saved_summary["hour_duration_s"] == pytest.approx(120.0)
    assert saved_summary["hour_duration_mismatch"] is True

    restart_h1 = fwd_out / "restart_hour_0001.npz"
    rmeta = load_init_state_metadata(restart_h1)
    assert rmeta["restart_hour"] == 1
    assert rmeta["mech"] == "cb6r5_ae7_aq"
    assert rmeta["grid_shape"] == [nz, ny, nx]
    assert isinstance(rmeta["bundle_fingerprint"], str) and len(rmeta["bundle_fingerprint"]) == 64

    # 2) resume_from rejects mismatched restart_hour (start_hour=0 vs restart_hour=1)
    with pytest.raises(ValueError, match="restart_hour"):
        runner_mod.main(
            [
                _wcfg(
                    "bad_hr.json",
                    {
                        "bundle_dir": str(bundle_dir),
                        "output_dir": str(tmp_path / "bad_hr"),
                        "mode": "forward",
                        "start_hour": 0,
                        "hours": 1,
                        "resume_from": str(restart_h1),
                        "disable_aero": True,
                        "no_prefetch": True,
                    },
                )
            ]
        )

    # 3) resume_from rejects mismatched mech, grid_shape, and bundle_fingerprint
    bad_restart = tmp_path / "bad_meta_restart.npz"
    save_init_state_bundle(
        bad_restart,
        st0,
        dtype=np.float64,
        metadata={
            "restart_hour": 1,
            "mech": "cracmm2",
            "grid_shape": [nz + 1, ny, nx],
            "bundle_fingerprint": "0" * 64,
        },
    )
    with pytest.raises(ValueError, match="mech.*grid_shape.*bundle_fingerprint"):
        runner_mod.main(
            [
                _wcfg(
                    "bad_all.json",
                    {
                        "bundle_dir": str(bundle_dir),
                        "output_dir": str(tmp_path / "bad_all"),
                        "mode": "forward",
                        "start_hour": 1,
                        "hours": 1,
                        "resume_from": str(bad_restart),
                        "disable_aero": True,
                        "no_prefetch": True,
                    },
                )
            ]
        )

    # 4) allow_checkpoint_mismatch overrides restart metadata mismatch with a warning
    override_out = tmp_path / "override_out"
    capsys.readouterr()
    runner_mod.main(
        [
            _wcfg(
                "override.json",
                {
                    "bundle_dir": str(bundle_dir),
                    "output_dir": str(override_out),
                    "mode": "forward",
                    "start_hour": 0,
                    "hours": 1,
                    "steps_per_hour": 12,
                    "dt_sec": 300,
                    "resume_from": str(restart_h1),
                    "allow_checkpoint_mismatch": True,
                    "disable_aero": True,
                    "no_prefetch": True,
                },
            )
        ]
    )
    override_txt = capsys.readouterr().out
    assert "continuing due to --allow-checkpoint-mismatch" in override_txt
    assert json.loads((override_out / "run_summary.json").read_text())["hour_duration_mismatch"] is False

    # 5) Adjoint mode populates distinct vertical_weights_fingerprint in ckpt_meta
    captured_metas: list[dict[str, object]] = []

    def _stub_run_hourly_adjoint(
        _step_fn,
        s0,
        hour_controls,
        _n_h,
        **kwargs,
    ):
        captured_metas.append(dict(kwargs["checkpoint_meta"]))
        return HourlyAdjointResult(
            loss=jnp.asarray(1.0, dtype=jnp.float64),
            state0_grad=jax.tree_util.tree_map(jnp.zeros_like, s0),
            hour_grads=[jnp.zeros_like(u) for u in hour_controls],
            state_final=s0,
            outputs=None,
        )

    monkeypatch.setattr(runner_mod, "run_hourly_adjoint", _stub_run_hourly_adjoint)
    for tag, vw_str in [("w1", "1.0,0.0"), ("w2", "0.0,1.0")]:
        runner_mod.main(
            [
                _wcfg(
                    f"adj_{tag}.json",
                    {
                        "bundle_dir": str(bundle_dir),
                        "output_dir": str(tmp_path / f"adj_{tag}"),
                        "mode": "adjoint",
                        "hours": 1,
                        "steps_per_hour": 12,
                        "dt_sec": 300,
                        "vertical_weights": vw_str,
                        "disable_aero": True,
                        "no_prefetch": True,
                    },
                )
            ]
        )
    assert len(captured_metas) == 2
    assert captured_metas[0]["vertical"] == captured_metas[1]["vertical"]
    assert captured_metas[0]["vertical_weights_fingerprint"] != captured_metas[1]["vertical_weights_fingerprint"]


def test_evaluate_12se1_netcdf_hour_slicing_rho1_and_all_deposition_nans(tmp_path: Path) -> None:
    """`evaluate_12se1` slices NetCDF refs & bundle `airdens` by parsed hour indices and counts NaNs in all numeric arrays."""
    import netCDF4

    eval_path = REPO_ROOT / "scripts" / "evaluate_12se1.py"
    spec = importlib.util.spec_from_file_location("evaluate_12se1_slice_test_mod", eval_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)

    ny, nx = 2, 2
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    # Create two daily NetCDF files (48h total) where O3 ACONC [ppmV] = (h + 1) * 1e-3 and O3 DRYDEP = (h + 1) * 0.1
    mw_o3 = 48.0
    for day_idx, date_str in enumerate(("20220701", "20220702")):
        for prefix, scale in (("CCTM_ACONC", 1.0e-3), ("CCTM_DRYDEP", 0.1)):
            nc_path = ref_dir / f"{prefix}_v6_{date_str}.nc"
            with netCDF4.Dataset(nc_path, "w") as ds:
                ds.createDimension("TSTEP", 24)
                ds.createDimension("LAY", 1)
                ds.createDimension("ROW", ny)
                ds.createDimension("COL", nx)
                var = ds.createVariable("O3", "f8", ("TSTEP", "LAY", "ROW", "COL"))
                for h_local in range(24):
                    h_abs = day_idx * 24 + h_local
                    var[h_local, 0, :, :] = (h_abs + 1) * scale

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "hourly").mkdir(parents=True)
    jax_dir = tmp_path / "jax_out"
    jax_dir.mkdir()

    target_hours = (15, 26)
    for h in target_hours:
        rho_h = 1.0 + 0.01 * h
        np.savez(
            bundle_dir / "hourly" / f"hour_{h:04d}.npz",
            airdens=np.full((1, ny, nx), rho_h, dtype=np.float64),
        )
        # Match EPA O3 ACONC and DRYDEP exactly at hour h (converting kg/ha back to ppmV*m)
        o3_ppm = (h + 1) * 1.0e-3
        o3_ddep_kgha = (h + 1) * 0.1
        o3_ddep_raw = o3_ddep_kgha / ((mw_o3 / eval_mod._MWAIR_G_MOL) * rho_h * 1.0e-2)
        extra_nans: dict[str, np.ndarray] = {}
        if h == target_hours[1]:
            # Inject 1 NaN into each of the 4 deposition moment arrays + an extra aelmo array
            for key in ("aero_ddep_num", "aero_ddep_srf", "aero_wdep_num", "aero_wdep_srf"):
                arr = np.zeros((ny, nx, 3), dtype=np.float64)
                arr[0, 0, 0] = np.nan
                extra_nans[key] = arr
            extra_aelmo = np.zeros((1, ny, nx), dtype=np.float64)
            extra_aelmo[0, 1, 1] = np.inf
            extra_nans["aelmo_PM25_UNSPCRS"] = extra_aelmo
        np.savez(
            jax_dir / f"aconc_aelmo_hour_{h:04d}.npz",
            gas_species=np.array(["O3"]),
            gas_aconc=np.full((1, ny, nx, 1), o3_ppm, dtype=np.float64),
            ddep=np.full((ny, nx, 1), o3_ddep_raw, dtype=np.float64),
            **extra_nans,
        )

    out_dir = tmp_path / "eval_out"
    eval_cfg2 = tmp_path / "eval_slice_cfg.json"
    eval_cfg2.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_dir),
                "dates": "2022-07-01,2022-07-02",
                "no_plots": True,
            }
        ),
        encoding="utf-8",
    )
    summary = eval_mod.main([str(eval_cfg2)])
    assert summary["hours"] == list(target_hours)
    assert summary["drydep_rho1_source"] == "bundle_airdens"
    assert summary["surface_gas_ppb"]["O3"]["rmse"] < 1.0e-9
    assert summary["drydep_kg_ha"]["O3"]["rmse"] < 1.0e-9
    assert summary["non_finite_count"] == 5

    # Out-of-range hour index must raise IndexError in _concat_ref_var
    aconc_paths = eval_mod._find_daily_ref_files(ref_dir, "CCTM_ACONC", ["2022-07-01"])
    with pytest.raises(IndexError, match="out of range"):
        eval_mod._concat_ref_var(aconc_paths, ("O3",), [24], layer=0)

