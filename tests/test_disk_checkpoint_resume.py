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
        "cmaq_iso_compat": True,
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
        msfd2=jnp.ones((ny, nx), dtype=jnp.float64),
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
    summary = eval_mod.main(
        [
            "--jax-dir",
            str(jax_dir),
            "--ref-dir",
            str(ref_dir),
            "--output-dir",
            str(out_dir),
            "--no-plots",
        ]
    )
    assert summary["hours"] == [15, 16]
    assert summary["non_finite_count"] == 1

