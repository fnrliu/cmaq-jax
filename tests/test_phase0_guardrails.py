"""Regression tests for Phase 0 reproducibility, diagnostic, and safety guardrails."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cmaq_jax.aelmo import save_aconc_and_aelmo_npz
from cmaq_jax.box import CB6r5Model
from cmaq_jax.driver_3d import (
    Grid3D,
    Met3D,
    ROS3StepDiagnostics,
    ROS3UnfinishedError,
    State3D,
    run_3d_hour,
    run_hourly_adjoint,
    run_hourly_hvp,
)
from cmaq_jax.hardware import (
    HardwareInfo,
    _candidate_cudart_libs,
    _query_cuda_mem_get_info_gb,
    _resolve_nvidia_smi_gpu_id,
    detect_hardware,
    format_auto_chunk_summary,
    resolve_auto_chunk_profile,
)
from cmaq_jax.rates import calc_rconst
from cmaq_jax.solvers.ros3 import ROS3Config, ROS3Diagnostics, ros3_integrate

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_ros3_defaults_match_ros3_config() -> None:
    """Every workflow CLI's ROS3 defaults must come from ROS3Config() (single source of truth)."""
    ref = ROS3Config()
    scripts = (
        ("scripts/run_12se1_gpu.py", "run_12se1_gpu_p0"),
        ("scripts/verify_12se1_sensitivities.py", "verify_sens_p0"),
        ("scripts/verify_hvp_bruteforce_sweep.py", "verify_sweep_p0"),
    )
    for rel_path, mod_name in scripts:
        mod = _load_script(rel_path, mod_name)
        parser = mod.build_arg_parser()
        assert parser.get_default("rtol") == ref.rtol, rel_path
        assert parser.get_default("atol") == ref.atol, rel_path
        assert parser.get_default("ros3_dt_min") == ref.dt_min, rel_path
        assert parser.get_default("ros3_max_steps") == ref.max_steps, rel_path


def test_ros3_clamped_mass_per_species_accepted_steps_only() -> None:
    """Clamped mass is tracked per species and accumulated only on accepted steps."""
    model = CB6r5Model.from_def()
    spc = model.mech.species_index
    rj = jnp.zeros((len(model.mech.photab),), dtype=jnp.float64)
    het = jnp.zeros((len(model.mech.hetero),), dtype=jnp.float64)
    rki = calc_rconst(model.rtab, 298.15, 1.0, 15000.0, rj, het, 0.0, False)
    het_idx = next(i for i, r in enumerate(model.mech.reactions) if r.label == "HET_SO2_O3")
    rki_stiff = rki.at[het_idx].set(4.0e14)

    y0 = model.make_conc({"O3": 0.050, "NO2": 0.010, "NO": 0.002, "SO2": 1.0e-5})

    # Rejected-only run (legacy dt_min=1e-8 stalls at t=0 with 0 accepted steps): clamped mass must be 0
    cfg_stall = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_min=1.0e-8, max_steps=4)
    _, diag_stall = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_stall, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    assert isinstance(diag_stall, ROS3Diagnostics)
    assert int(diag_stall.n_steps) == 0
    assert bool(diag_stall.unfinished) is True
    assert diag_stall.clamped_mass.shape == (model.mech.n_species,)
    np.testing.assert_array_equal(np.asarray(diag_stall.clamped_mass), 0.0)

    # Normal run with finite accepted steps: clamped_mass is finite, non-negative, per-species, AD-safe
    cfg_ok = ROS3Config(rtol=1.0e-3, atol=1.0e-7, max_steps=128)
    _, diag_ok = jax.jit(
        lambda y: ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_ok, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
    )(y0)
    cm = np.asarray(diag_ok.clamped_mass)
    assert cm.shape == (model.mech.n_species,)
    assert np.all(np.isfinite(cm))
    assert np.all(cm >= 0.0)
    assert bool(diag_ok.unfinished) is False

    def _loss(y):
        yf, _ = ros3_integrate(
            model.ktab, y, rki_stiff, 5.0, config=cfg_ok, sparse_pattern=model.sparse_lu, return_diagnostics=True
        )
        return yf[spc["O3"]]

    g = np.asarray(jax.jit(jax.grad(_loss))(y0))
    assert np.all(np.isfinite(g))

    # Static gating: track_clamped_mass=False omits the carry and returns zero clamped_mass
    _, diag_gated = jax.jit(
        lambda y: ros3_integrate(
            model.ktab,
            y,
            rki_stiff,
            5.0,
            config=cfg_ok,
            sparse_pattern=model.sparse_lu,
            return_diagnostics=True,
            track_clamped_mass=False,
        )
    )(y0)
    assert bool(diag_gated.unfinished) is False
    assert int(diag_gated.n_steps) == int(diag_ok.n_steps)
    np.testing.assert_array_equal(np.asarray(diag_gated.clamped_mass), 0.0)


def test_hourly_adjoint_and_hvp_report_fwd_and_bwd_ros3_diagnostics() -> None:
    """run_hourly_adjoint and run_hourly_hvp expose matching forward and backward ROS3 diagnostics."""
    model = CB6r5Model.from_def()
    nz, ny, nx = 2, 2, 2
    n_spc = model.mech.n_species
    o3_i = model.mech.species_index["O3"]
    no_i = model.mech.species_index["NO"]

    conc0 = np.full((nz, ny, nx, n_spc), 1.0e-9, dtype=np.float64)
    conc0[:, :, :, o3_i] = 0.045
    conc0[:, :, :, no_i] = 0.004
    conc0[:, :, :, model.mech.species_index["NO2"]] = 0.008
    state0 = State3D.from_conc(jnp.asarray(conc0))

    grid = Grid3D(
        dx1=12000.0,
        dx2=12000.0,
        x3face=jnp.array([1.0, 0.90, 0.75], dtype=jnp.float64),
    )
    zf = jnp.broadcast_to(jnp.array([50.0, 300.0])[:, None, None], (nz, ny, nx))
    zh = jnp.broadcast_to(jnp.array([25.0, 175.0])[:, None, None], (nz, ny, nx))
    rj = jnp.zeros((nz, ny, nx, len(model.mech.photab)), dtype=jnp.float64)
    if "NO2_SAPRC99" in model.mech.photab:
        rj = rj.at[:, :, :, model.mech.photab.index("NO2_SAPRC99")].set(0.45)
    elif len(model.mech.photab) > 0:
        rj = rj.at[:, :, :, 0].set(0.3)
    emis_base = jnp.zeros((ny, nx, n_spc), dtype=jnp.float64).at[:, :, no_i].set(1.0e-6)
    met = Met3D(
        rhoj=jnp.full((nz, ny, nx), 8500.0, dtype=jnp.float64),
        u=jnp.zeros((nz, ny, nx + 1), dtype=jnp.float64),
        v=jnp.zeros((nz, ny + 1, nx), dtype=jnp.float64),
        bcon=None,
        zf=zf,
        zh=zh,
        kz=jnp.broadcast_to(jnp.array([5.0, 0.0])[:, None, None], (nz, ny, nx)),
        pbl=jnp.full((ny, nx), 500.0, dtype=jnp.float64),
        hol=jnp.full((ny, nx), -1.0, dtype=jnp.float64),
        convct=jnp.zeros((ny, nx), dtype=jnp.bool_),
        lcbl=jnp.ones((ny, nx), dtype=jnp.int32),
        temp=jnp.full((nz, ny, nx), 298.0, dtype=jnp.float64),
        pres=jnp.full((nz, ny, nx), 1.0, dtype=jnp.float64),
        h2o=jnp.full((nz, ny, nx), 15000.0, dtype=jnp.float64),
        rj=rj,
        het=jnp.zeros((nz, ny, nx, len(model.mech.hetero)), dtype=jnp.float64),
        seawater=jnp.zeros((nz, ny, nx), dtype=jnp.float64),
        lsunlight=jnp.ones((nz, ny, nx), dtype=jnp.bool_),
        vd=jnp.zeros((ny, nx, n_spc), dtype=jnp.float64),
        emis=emis_base,
    )

    def _run_case(max_steps: int):
        cfg = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=max_steps)

        def _hour_step(st: State3D, u_scale: jax.Array):
            m_scaled = Met3D(**{**st.__dict__}) if False else met
            m_scaled = jax.tree_util.tree_map(lambda x: x, met)
            m_scaled = Met3D(
                **{
                    f.name: (emis_base * u_scale if f.name == "emis" else getattr(m_scaled, f.name))
                    for f in Met3D.__dataclass_fields__.values()
                }
            )
            return run_3d_hour(
                model.rtab,
                model.ktab,
                st,
                m_scaled,
                grid,
                n_steps=2,
                dt_sec=300.0,
                ros3_config=cfg,
                sparse_pattern=model.sparse_lu,
                vdiff_n_substeps=2,
                hadv_n_substeps=1,
                hdiff_n_substeps=1,
                return_ros3_diagnostics=True,
            )

        def _loss_fn(hr_out, _aux):
            return jnp.mean(hr_out.aconc[0, :, :, o3_i])

        u0 = [jnp.asarray(1.0, dtype=jnp.float64)]
        du = [jnp.asarray(1.0, dtype=jnp.float64)]
        adj_res = run_hourly_adjoint(
            _hour_step, state0, u0, n_hours=1, hour_loss_fn=_loss_fn, jit_hour=True
        )
        zero_st = jax.tree_util.tree_map(jnp.zeros_like, state0)
        hvp_res = run_hourly_hvp(
            _hour_step, state0, zero_st, u0, du, n_hours=1, hour_loss_fn=_loss_fn, jit_hour=True
        )
        return adj_res, hvp_res

    # Tight step budget: both fwd and bwd must report unfinished > 0 and match
    adj_tight, hvp_tight = _run_case(max_steps=1)
    for res in (adj_tight, hvp_tight):
        assert isinstance(res.ros3_diag_fwd, ROS3StepDiagnostics)
        assert isinstance(res.ros3_diag_bwd, ROS3StepDiagnostics)
        assert int(res.ros3_diag_fwd.unfinished_cells) == nz * ny * nx * 2
        assert int(res.ros3_diag_bwd.unfinished_cells) == int(res.ros3_diag_fwd.unfinished_cells)
        assert int(res.ros3_diag_bwd.max_steps_used) == int(res.ros3_diag_fwd.max_steps_used)
        assert np.isfinite(float(res.hour_grads[0]))
    assert np.isfinite(float(hvp_tight.hour_hvps[0]))

    # Sufficient budget: both fwd and bwd report 0 unfinished cells
    adj_ok, hvp_ok = _run_case(max_steps=32)
    for res in (adj_ok, hvp_ok):
        assert res.ros3_diag_fwd is not None and res.ros3_diag_bwd is not None
        assert int(res.ros3_diag_fwd.unfinished_cells) == 0
        assert int(res.ros3_diag_bwd.unfinished_cells) == 0
        assert int(res.ros3_diag_fwd.max_steps_used) >= 1
        assert int(res.ros3_diag_bwd.max_steps_used) == int(res.ros3_diag_fwd.max_steps_used)
        assert res.ros3_diag_fwd.clamped_mass_by_species.shape == (n_spc,)

    # Fail-fast check: abort right after forward sweep without running the reverse sweep
    cfg_tight = ROS3Config(rtol=1.0e-3, atol=1.0e-7, dt_start=0.05, max_steps=1)
    call_count = {"n": 0}

    def _counting_step(st: State3D, u_scale: jax.Array):
        call_count["n"] += 1
        m_scaled = Met3D(
            **{
                f.name: (emis_base * u_scale if f.name == "emis" else getattr(met, f.name))
                for f in Met3D.__dataclass_fields__.values()
            }
        )
        return run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            m_scaled,
            grid,
            n_steps=2,
            dt_sec=300.0,
            ros3_config=cfg_tight,
            sparse_pattern=model.sparse_lu,
            vdiff_n_substeps=2,
            hadv_n_substeps=1,
            hdiff_n_substeps=1,
            return_ros3_diagnostics=True,
            track_ros3_clamped_mass=False,
        )

    def _loss_fn_ff(hr_out, _aux):
        return jnp.mean(hr_out.aconc[0, :, :, o3_i])

    with pytest.raises(ROS3UnfinishedError, match="adjoint forward sweep") as exc_info:
        run_hourly_adjoint(
            _counting_step,
            state0,
            [jnp.asarray(1.0, dtype=jnp.float64)],
            n_hours=1,
            hour_loss_fn=_loss_fn_ff,
            jit_hour=False,
            fail_on_ros3_unfinished=True,
        )
    assert call_count["n"] == 1  # forward sweep only; backward pass was never entered
    assert int(exc_info.value.ros3_diag.unfinished_cells) == nz * ny * nx * 2


def test_adjoint_checkpoint_abort_sidecar_reuse_and_reverse_fail_fast(tmp_path: Path) -> None:
    """Aborted checkpoints are rejected on resume/reuse, sidecar diags trigger reuse fail-fast, and reverse fails per hour."""
    from cmaq_jax.driver_3d import HourlyStepOutput

    n_spc = 2
    state0 = State3D.from_conc(jnp.ones((1, 1, 1, n_spc), dtype=jnp.float64))

    def _make_step(unfin_count: int, counter: dict[str, int] | None = None):
        def _step(st: State3D, u: jax.Array) -> HourlyStepOutput:
            if counter is not None:
                counter["n"] += 1
            st_next = State3D(conc=st.conc * (1.0 + 0.1 * u), ddep=st.ddep, xy_first=st.xy_first)
            diag = ROS3StepDiagnostics(
                unfinished_cells=jnp.asarray(unfin_count, dtype=jnp.int32),
                max_shortfall_s=jnp.asarray(10.0 if unfin_count > 0 else 0.0, dtype=jnp.float64),
                max_steps_used=jnp.asarray(1, dtype=jnp.int32),
                clamped_mass_by_species=jnp.zeros((n_spc,), dtype=jnp.float64),
            )
            return HourlyStepOutput(
                state_end=st_next,
                aconc=st_next.conc,
                nr_aconc=None,
                aero_aconc=None,
                ddep_hour=st.ddep,
                nr_ddep_hour=None,
                aero_ddep_hour=None,
                ros3_diag=diag,
            )

        return _step

    def _loss(out: HourlyStepOutput, _aux) -> jax.Array:
        return jnp.sum(out.aconc)

    u2 = [jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)]

    # 1) Abort on hour 0 marks checkpoint_meta.json aborted=True and rejects resume/reuse
    ckpt_abort = tmp_path / "ckpt_abort"
    with pytest.raises(ROS3UnfinishedError, match="adjoint forward sweep at hour 0"):
        run_hourly_adjoint(
            _make_step(3),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            checkpoint_dir=ckpt_abort,
            checkpoint_meta={"mech": "test"},
            fail_on_ros3_unfinished=True,
        )
    assert not (ckpt_abort / "fwd_state_h0001.npz").exists()
    meta_ab = json.loads((ckpt_abort / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert meta_ab["aborted"] is True

    with pytest.raises(ValueError, match="aborted=True"):
        run_hourly_adjoint(
            _make_step(0),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            checkpoint_dir=ckpt_abort,
            resume=True,
            checkpoint_meta={"mech": "test"},
        )
    # allow_checkpoint_mismatch=True MUST NOT silently override aborted=True
    with pytest.raises(ValueError, match="aborted=True"):
        run_hourly_adjoint(
            _make_step(0),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            checkpoint_dir=ckpt_abort,
            resume=True,
            checkpoint_meta={"mech": "test"},
            allow_checkpoint_mismatch=True,
        )

    # 2) Non-failing run writes fwd_ros3_diag_h*.npz; reusing with fail_on_ros3_unfinished=True catches it!
    ckpt_warn = tmp_path / "ckpt_warn"
    run_hourly_adjoint(
        _make_step(2),
        state0,
        u2,
        n_hours=2,
        hour_loss_fn=_loss,
        jit_hour=False,
        checkpoint_dir=ckpt_warn,
        checkpoint_meta={"mech": "test"},
        fail_on_ros3_unfinished=False,
    )
    assert (ckpt_warn / "fwd_ros3_diag_h0000.npz").is_file()
    assert (ckpt_warn / "fwd_ros3_diag_h0001.npz").is_file()

    rev_calls = {"n": 0}
    with pytest.raises(ROS3UnfinishedError, match="adjoint forward sweep"):
        run_hourly_adjoint(
            _make_step(0, counter=rev_calls),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            reuse_forward_dir=ckpt_warn,
            checkpoint_meta={"mech": "test"},
            fail_on_ros3_unfinished=True,
        )
    assert rev_calls["n"] == 0

    # 3) Reverse sweep fails per-hour when bwd_diag_h has unfinished cells (hour 1 fails -> hour 0 never runs)
    ckpt_clean = tmp_path / "ckpt_clean"
    run_hourly_adjoint(
        _make_step(0),
        state0,
        u2,
        n_hours=2,
        hour_loss_fn=_loss,
        jit_hour=False,
        checkpoint_dir=ckpt_clean,
        checkpoint_meta={"mech": "test"},
    )
    bwd_calls = {"n": 0}
    with pytest.raises(ROS3UnfinishedError, match="adjoint reverse sweep at hour 1"):
        run_hourly_adjoint(
            _make_step(4, counter=bwd_calls),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            reuse_forward_dir=ckpt_clean,
            checkpoint_meta={"mech": "test"},
            fail_on_ros3_unfinished=True,
        )
    assert bwd_calls["n"] == 1  # aborted at hour 1, never ran hour 0

    # 4) Missing sidecar under reuse_forward_dir: refuses when fail_on_ros3_unfinished=True,
    #    warns and reports partial ros3_diag_fwd_hours when fail_on_ros3_unfinished=False.
    (ckpt_clean / "fwd_ros3_diag_h0001.npz").unlink()
    with pytest.raises(RuntimeError, match="1/2 hours"):
        run_hourly_adjoint(
            _make_step(0),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            reuse_forward_dir=ckpt_clean,
            checkpoint_meta={"mech": "test"},
            fail_on_ros3_unfinished=True,
        )
    with pytest.warns(UserWarning, match="1/2 hours"):
        res_partial = run_hourly_adjoint(
            _make_step(0),
            state0,
            u2,
            n_hours=2,
            hour_loss_fn=_loss,
            jit_hour=False,
            reuse_forward_dir=ckpt_clean,
            checkpoint_meta={"mech": "test"},
            fail_on_ros3_unfinished=False,
        )
    assert res_partial.ros3_diag_fwd_hours == 1
    assert res_partial.ros3_diag_bwd_hours == 2


def test_runner_p0_provenance_mixed_warning_and_fail_on_unfinished(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify run_summary provenance, adjoint ROS3 diagnostics, mixed-sensitivity warning, and fail guard."""
    cli_test = _load_script("tests/test_12se1_cli.py", "test_12se1_cli_p0")
    prep_mod = _load_script("scripts/preprocess_12se1.py", "preprocess_12se1_p0")
    runner_mod = _load_script("scripts/run_12se1_gpu.py", "run_12se1_gpu_p0_run")

    raw_dir = cli_test._build_epa_layout_mini_12se1(tmp_path / "raw")
    bundle_dir = tmp_path / "bundle"
    prep_cfg = tmp_path / "prep.json"
    prep_cfg.write_text(
        json.dumps(
            {
                **cli_test.LEGACY_PRE_PHYSICS,
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_dir),
                "dates": "2022-07-01",
                "hours": 2,
                "disable_cldproc": True,
            }
        ),
        encoding="utf-8",
    )
    prep_mod.main([str(prep_cfg)])

    base_run = {
        "bundle_dir": str(bundle_dir),
        "start_hour": 0,
        "hours": 1,
        "steps_per_hour": 1,
        "dt_sec": 60.0,
        "disable_aero": True,
        "disable_cldproc": True,
        "no_prefetch": True,
        "no_checkpoint_chunks": True,
        "no_checkpoint_operators": True,
        "vdiff_n_substeps": 2,
        "hadv_n_substeps": 1,
        "hdiff_n_substeps": 1,
    }

    # 1) Mixed-precision adjoint: warning emitted, matmul precision == highest, ROS3 diag in summary
    adj_dir = tmp_path / "adj_mixed"
    adj_cfg = tmp_path / "adj_mixed.json"
    adj_cfg.write_text(
        json.dumps(
            {
                **base_run,
                "output_dir": str(adj_dir),
                "mode": "adjoint",
                "precision": "mixed",
                "ctrl_species": "NO,NO2",
                "ros3_max_steps": 32,
            }
        ),
        encoding="utf-8",
    )
    adj_sum = runner_mod.main([str(adj_cfg)])
    captured = capsys.readouterr().out
    assert "WARNING: --precision mixed combined with sensitivity --mode adjoint" in captured
    assert adj_sum["jax_default_matmul_precision"] == "highest"
    assert adj_sum["ros3_clamped_mass_tracked"] is False
    assert "git_sha" in adj_sum and "git_dirty" in adj_sum
    if (REPO_ROOT / ".git").exists():
        assert adj_sum["git_sha"] is not None
        assert isinstance(adj_sum["git_dirty"], bool)
    assert adj_sum["atol"] == ROS3Config().atol
    assert adj_sum["rtol"] == ROS3Config().rtol
    assert adj_sum["ros3_dt_min"] == ROS3Config().dt_min
    assert adj_sum["ros3_unfinished_cells_total"] == 0
    assert adj_sum["ros3_diag_coverage"] == "1/1 hours"
    assert adj_sum["ros3_diag_bwd_coverage"] == "1/1 hours"
    assert "vram_source" in adj_sum
    assert adj_sum["ros3_diag_fwd"] is not None
    assert adj_sum["ros3_diag_bwd"] is not None
    assert adj_sum["ros3_diag_fwd_bwd_match"] is True
    assert "N_species_ppm" in adj_sum["ros3_clamped_mass_families_ppm"]
    assert "S_species_ppm" in adj_sum["ros3_clamped_mass_families_ppm"]

    disk_sum = json.loads((adj_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert disk_sum["ros3_unfinished_cells_total"] == 0
    assert disk_sum["ros3_diag_fwd_bwd_match"] is True

    # 2) fail_on_ros3_unfinished raises RuntimeError when budget is exhausted, after writing summary
    #    and WITHOUT writing restart_hour_0001.npz or fwd_state_h0001.npz; marks fwd_ckpt_dir aborted.
    fail_dir = tmp_path / "fwd_fail"
    fwd_ckpt_dir = tmp_path / "fwd_fail_ckpts"
    fail_cfg = tmp_path / "fwd_fail.json"
    fail_cfg.write_text(
        json.dumps(
            {
                **base_run,
                "output_dir": str(fail_dir),
                "mode": "forward",
                "precision": "fp64",
                "dt_sec": 300.0,
                "ros3_max_steps": 1,
                "restart_every": 1,
                "save_forward_checkpoints": str(fwd_ckpt_dir),
                "fail_on_ros3_unfinished": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="exhausted max_steps"):
        runner_mod.main([str(fail_cfg)])
    fail_sum = json.loads((fail_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert fail_sum["ros3_unfinished_cells_total"] > 0
    assert (fail_dir / "aconc_aelmo_hour_0000.npz").is_file()
    assert not (fail_dir / "restart_hour_0001.npz").exists()
    assert not (fwd_ckpt_dir / "fwd_state_h0001.npz").exists()
    aborted_meta = json.loads((fwd_ckpt_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert aborted_meta["aborted"] is True


def test_evaluate_12se1_requires_bundle_dir_by_default(tmp_path: Path) -> None:
    """evaluate_12se1.py must refuse to run without bundle_dir unless allow_constant_rho1 is set."""
    eval_mod = _load_script("scripts/evaluate_12se1.py", "evaluate_12se1_p0")
    jax_dir = tmp_path / "jax_out"
    ref_dir = tmp_path / "ref"
    out_dir = tmp_path / "eval_out"
    jax_dir.mkdir()
    ref_dir.mkdir()

    cfg = tmp_path / "eval_no_bundle.json"
    cfg.write_text(
        json.dumps(
            {
                "jax_dir": str(jax_dir),
                "ref_dir": str(ref_dir),
                "output_dir": str(out_dir),
                "dates": "2022-07-01",
                "no_plots": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="requires 'bundle_dir'"):
        eval_mod.main([str(cfg)])


def test_hardware_vram_headroom_and_shared_gpu_free_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """VRAM headroom, max_vram_gb, and free-VRAM caps reduce the auto-chunking budget."""
    hw_excl = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA H100 80GB HBM3",
        vram_gb=80.0,
        cpu_ram_gb=256.0,
        cpu_count=32,
        vram_free_gb=79.0,
    )
    hw_shared = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA H100 80GB HBM3",
        vram_gb=80.0,
        cpu_ram_gb=256.0,
        cpu_count=32,
        vram_free_gb=24.0,
    )

    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    p_base = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_excl)
    p_head = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_excl, vram_headroom_gb=20.0)
    p_cap = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_excl, max_vram_gb=24.0)
    p_shared = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_shared)

    assert p_head.work_budget_gb < p_base.work_budget_gb
    assert p_cap.work_budget_gb < p_base.work_budget_gb
    assert p_shared.work_budget_gb == pytest.approx(p_cap.work_budget_gb, rel=1e-6)
    assert p_shared.chem_chunk_size <= p_base.chem_chunk_size

    # With preallocation enabled, vram_free_gb must not falsely shrink budget
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    p_prealloc = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_shared)
    assert p_prealloc.work_budget_gb > p_shared.work_budget_gb

    # CUDA_VISIBLE_DEVICES targeting for nvidia-smi -i
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4")
    assert _resolve_nvidia_smi_gpu_id(None) == "3"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc-123")
    assert _resolve_nvidia_smi_gpu_id(None) == "GPU-abc-123"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _resolve_nvidia_smi_gpu_id(None) == "0"

    # jax_in_use_gb avoids double-counting already-loaded state0 against vram_free_gb
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    hw_loaded = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA L4",
        vram_gb=24.0,
        cpu_ram_gb=64.0,
        cpu_count=8,
        vram_free_gb=20.0,
        jax_in_use_gb=4.0,
    )
    hw_other = HardwareInfo(
        platform="gpu",
        device_kind="NVIDIA L4",
        vram_gb=24.0,
        cpu_ram_gb=64.0,
        cpu_count=8,
        vram_free_gb=20.0,
        jax_in_use_gb=0.0,
    )
    p_loaded = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_loaded)
    p_other = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, hardware=hw_other)
    assert p_loaded.work_budget_gb > p_other.work_budget_gb


def test_hardware_cudart_device_selection_and_vram_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cudaMemGetInfo calls cudaSetDevice(local_hardware_id), discovers wheel/CUDA_HOME libs, and logs vram_source."""
    import ctypes
    import cmaq_jax.hardware as hw_mod

    # 1) CUDA_HOME discovery
    fake_cuda = tmp_path / "cuda"
    (fake_cuda / "lib64").mkdir(parents=True)
    fake_so = fake_cuda / "lib64" / "libcudart.so.12"
    fake_so.write_bytes(b"")
    monkeypatch.setenv("CUDA_HOME", str(fake_cuda))
    assert str(fake_so) in _candidate_cudart_libs()

    # 2) Mock ctypes.CDLL to verify cudaSetDevice(local_hardware_id), cudaMemGetInfo, and device restore
    calls: list[tuple[str, int]] = []

    class _FakeCudart:
        def cudaGetDevice(self, out_ptr):
            out_ptr._obj.value = 0
            return 0

        def cudaSetDevice(self, dev_c):
            calls.append(("set", int(dev_c.value)))
            return 0

        def cudaMemGetInfo(self, free_ptr, total_ptr):
            free_ptr._obj.value = 60 * (1024 ** 3)
            total_ptr._obj.value = 80 * (1024 ** 3)
            return 0

    class _FakeGpuDevice:
        platform = "gpu"
        device_kind = "NVIDIA H100 80GB HBM3"
        local_hardware_id = 2
        id = 2

        def memory_stats(self):
            return {"bytes_limit": 76 * (1024 ** 3), "pool_bytes": 4 * (1024 ** 3)}

    monkeypatch.setattr(hw_mod, "_candidate_cudart_libs", lambda: ["fake_libcudart.so"])
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _FakeCudart())

    tot, free = _query_cuda_mem_get_info_gb(_FakeGpuDevice())
    assert tot == pytest.approx(80.0)
    assert free == pytest.approx(60.0)
    assert calls == [("set", 2), ("set", 0)]

    info_cu = detect_hardware(_FakeGpuDevice())
    assert info_cu.vram_source == "cudart"
    assert info_cu.vram_gb == pytest.approx(76.0)
    assert info_cu.vram_total_gb == pytest.approx(80.0)
    assert info_cu.vram_free_gb == pytest.approx(60.0)
    assert info_cu.jax_in_use_gb == pytest.approx(4.0)

    # 3) Fallback to nvidia-smi then memory_stats
    monkeypatch.setattr(hw_mod, "_query_cuda_mem_get_info_gb", lambda _dev=None: (None, None))
    monkeypatch.setattr(
        hw_mod, "_query_nvidia_smi_vram_total_and_free_gb", lambda gpu_id=None: (80.0, 50.0)
    )
    info_smi = detect_hardware(_FakeGpuDevice())
    assert info_smi.vram_source == "nvidia-smi"
    assert info_smi.vram_gb == pytest.approx(76.0)
    assert info_smi.vram_total_gb == pytest.approx(80.0)
    assert info_smi.vram_free_gb == pytest.approx(50.0)

    monkeypatch.setattr(
        hw_mod, "_query_nvidia_smi_vram_total_and_free_gb", lambda gpu_id=None: (None, None)
    )
    info_stats = detect_hardware(_FakeGpuDevice())
    assert info_stats.vram_source == "memory_stats"
    assert info_stats.vram_gb == pytest.approx(76.0)
    assert info_stats.vram_total_gb is None


def test_gpu_sm_count_detection_and_speed_target() -> None:
    """SM count comes from PJRT core_count, cudart, or the device name, and sets the chemistry speed target."""
    from types import SimpleNamespace

    from cmaq_jax.hardware import (
        _chem_speed_target,
        _parse_sm_count_from_device_kind,
        _resolve_sm_count,
    )

    assert _parse_sm_count_from_device_kind("NVIDIA L4") == 58
    assert _parse_sm_count_from_device_kind("NVIDIA L40S") == 142
    assert _parse_sm_count_from_device_kind("NVIDIA A100-SXM4-80GB") == 108
    assert _parse_sm_count_from_device_kind("NVIDIA A10G") == 80
    assert _parse_sm_count_from_device_kind("NVIDIA H100 PCIe") == 114
    assert _parse_sm_count_from_device_kind("NVIDIA H100 NVL") == 132
    assert _parse_sm_count_from_device_kind("NVIDIA H200") == 132
    assert _parse_sm_count_from_device_kind("Unknown accelerator") is None

    # PJRT core_count wins over the name table
    assert _resolve_sm_count(SimpleNamespace(core_count=60, local_hardware_id=0), "NVIDIA L4") == (60, "pjrt")

    l4 = HardwareInfo(platform="gpu", device_kind="NVIDIA L4", vram_gb=16.5, cpu_ram_gb=53.0, cpu_count=12,
                      sm_count=58, sm_source="cudart")
    assert _chem_speed_target(l4) == 1044  # 18 cells/SM x 58 SMs, before 64-alignment
    p = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="forward", precision="mixed", hardware=l4)
    assert (p.chem_chunk_size, p.chem_chunk_basis, p.chem_chunk_target) == (1024, "speed", 1044)
    assert p.checkpoint_chunks is False and p.checkpoint_operators is False
    assert "[speed, 58 SMs]" in format_auto_chunk_summary(p)

    # Reverse modes rematerialize; HVP on a small GPU keeps the 1024 chem floor and warns
    with pytest.warns(UserWarning, match="minimum chem_chunk_size=1024"):
        p_hvp = resolve_auto_chunk_profile(nz=35, ny=80, nx=100, mode="hvp", precision="fp64", hardware=l4)
    assert p_hvp.checkpoint_chunks is True and p_hvp.checkpoint_operators is True
    assert p_hvp.chem_chunk_basis == "memory" and p_hvp.chem_chunk_size == 1024
