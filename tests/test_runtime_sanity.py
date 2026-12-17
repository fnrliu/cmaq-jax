"""Targeted tests for cheap stop_gradient runtime sanity diagnostics.

Verifies:
  1. YAML-only ``advanced.sanity`` schema parsing, EPA 12SE1 defaults, strict validation,
     and rejection of CLI flags.
  2. Clean 12SE1 driver fixture triggers zero warnings and produces bitwise-identical
     outputs (``ACONC``, ``AELMO``, ``DRYDEP``, ``restart``) with sanity checks on vs. off.
  3. Injecting negative ``APOC`` immediately after ``VDIFF`` triggers the warning naming
     the quantity, value, count, and exact ``(layer, row, col)`` without stopping the run.
  4. Threshold warnings fire cleanly for aerosol water, J-mode M2, KHETERO groups
     (N2O5, SO2, SO2_TMI, other, branching), NUMACC/NUMATKN, all 5 transport operators,
     NaN propagation, and reused EBI halving counts.
  5. Bitwise identity and zero AD/JVP interference when wrapped in ``jax.grad`` / ``jax.jvp``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cmaq_jax.driver_3d as d3
from cmaq_jax.aero import build_aero_mech_map
from cmaq_jax.aero_data import IACC, N_MODE
from cmaq_jax.box import CB6r5Model
from cmaq_jax.config import parse_yaml_only_config, save_resolved_config
from cmaq_jax.driver_3d import EBIStepDiagnostics, run_3d_hour
from cmaq_jax.io_cmaq import HourlyBundleLoader
from cmaq_jax.sanity import (
    OP_GRAV_SETL,
    OP_HADV,
    OP_HDIFF,
    OP_VDIFF,
    OP_ZADV,
    SanityConfig,
    SanityDiagnostics,
    format_sanity_warnings,
    zero_sanity_diagnostics,
)
from cmaq_jax.solvers.ros3 import ROS3Config

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prepare_mini_12se1_bundle(tmp_path: Path) -> Path:
    import netCDF4 as nc

    preprocess_mod = _load_script_module("scripts/preprocess_12se1.py", "preprocess_12se1_sanity")
    cli_test_mod = _load_script_module("tests/test_12se1_cli.py", "test_12se1_cli_helper")
    raw_dir = cli_test_mod._build_epa_layout_mini_12se1(tmp_path / "raw_12se1")
    # Populate realistic EPA 12SE1 median trace aerosol species omitted from the minimal CLI fixture
    # (without AFEJ/AMNJ, CONMIN=1e-30 divides HETERO_SO2T by Fe*Mn ~ 1e-60).
    icon_path = raw_dir / "icbc" / "cb6r5_ae7_aq" / "ICON_v60_intel23.2_2022hd_12SE1_20220630.nc"
    bcon_path = raw_dir / "icbc" / "cb6r5_ae7_aq" / "BCON_v60_intel23.2_2022hd_12SE1_202207.nc"
    trace_aero = (("AFEJ", 5.0e-3), ("AMNJ", 2.0e-4), ("ACLJ", 1.0e-3), ("ANAJ", 2.0e-2))
    with nc.Dataset(icon_path, "a") as ds:
        for spc, val in trace_aero:
            if spc not in ds.variables:
                ds.createVariable(spc, "f4", ("TSTEP", "LAY", "ROW", "COL"))[:] = val
    with nc.Dataset(bcon_path, "a") as ds:
        for spc, val in trace_aero:
            if spc not in ds.variables:
                ds.createVariable(spc, "f4", ("TSTEP", "LAY", "PERIM"))[:] = val

    bundle_dir = tmp_path / "bundle_12se1"
    cfg_path = tmp_path / "prep.json"
    cfg_path.write_text(
        json.dumps(
            {
                **cli_test_mod.LEGACY_PRE_PHYSICS,
                "input_dir": str(raw_dir),
                "output_dir": str(bundle_dir),
                "dates": "2022-07-01,2022-07-02",
            }
        ),
        encoding="utf-8",
    )
    summary = preprocess_mod.main([str(cfg_path)])
    assert summary["all_finite"] is True
    return bundle_dir


def test_sanity_yaml_config_defaults_overrides_and_validation(tmp_path: Path) -> None:
    """YAML ``advanced.sanity`` parses cleanly, defaults enabled=True, and rejects CLI flags."""
    run_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_sanity_cfg")
    pre_mod = _load_script_module("scripts/preprocess_cmaq.py", "preprocess_cmaq_sanity_cfg")

    # 1. Bundled templates parse cleanly with SanityConfig defaults
    for rel in ("configs/run_12se1.yaml", "configs/12se1_cmaq_v6.0_benchmark_parity.yaml"):
        args = parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(REPO_ROOT / rel)],
            section="run",
            required_fields=("bundle_dir", "output_dir"),
        )
        assert isinstance(args.sanity, SanityConfig)
        assert args.sanity == SanityConfig()
        assert args.sanity.enabled is True

    # 2. Omitted sanity block still defaults to enabled SanityConfig()
    minimal = tmp_path / "minimal.yaml"
    minimal.write_text("bundle_dir: ./b\noutput_dir: ./o\n", encoding="utf-8")
    min_args = parse_yaml_only_config(
        run_mod.build_arg_parser(),
        [str(minimal)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert min_args.sanity == SanityConfig()

    # 3. Custom overrides under advanced.sanity + resolved_config.json serialization
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "bundle_dir: ./b\n"
        "output_dir: ./o\n"
        "advanced:\n"
        "  sanity:\n"
        "    enabled: false\n"
        "    max_aerosol_water_ugm3: 1234.5\n"
        "    max_ebi_halvings: 3\n"
        "    max_khetero_branching: null\n",
        encoding="utf-8",
    )
    c_args = parse_yaml_only_config(
        run_mod.build_arg_parser(),
        [str(custom)],
        section="run",
        required_fields=("bundle_dir", "output_dir"),
    )
    assert c_args.sanity.enabled is False
    assert c_args.sanity.max_aerosol_water_ugm3 == 1234.5
    assert c_args.sanity.max_ebi_halvings == 3
    assert c_args.sanity.max_khetero_branching is None
    assert c_args.sanity.max_j_m2 == SanityConfig().max_j_m2

    resolved = save_resolved_config(tmp_path / "out_cfg", section="run", args=c_args)
    saved = json.loads(resolved.read_text(encoding="utf-8"))
    assert saved["options"]["sanity"]["enabled"] is False
    assert saved["options"]["sanity"]["max_aerosol_water_ugm3"] == 1234.5
    assert saved["options"]["sanity"]["max_khetero_branching"] is None

    # 4. Unknown keys, bad types, negative values, wrong section, and CLI flags are rejected
    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nadvanced:\n  sanity:\n    bogus_key: 1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        parse_yaml_only_config(run_mod.build_arg_parser(), [str(bad_key)], section="run")

    bad_neg = tmp_path / "bad_neg.yaml"
    bad_neg.write_text(
        "bundle_dir: ./b\noutput_dir: ./o\nadvanced:\n  sanity:\n    max_j_m2: -1.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">= 0"):
        parse_yaml_only_config(run_mod.build_arg_parser(), [str(bad_neg)], section="run")

    wrong_sec = tmp_path / "wrong_sec.yaml"
    wrong_sec.write_text(
        "input_dir: ./in\noutput_dir: ./out\nadvanced:\n  sanity:\n    enabled: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown config key"):
        parse_yaml_only_config(pre_mod.build_arg_parser(), [str(wrong_sec)], section="preprocess")

    with pytest.raises(SystemExit):
        parse_yaml_only_config(
            run_mod.build_arg_parser(),
            [str(minimal), "--sanity"],
            section="run",
        )


def test_clean_fixture_no_warnings_and_bitwise_identical_on_vs_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Clean 12SE1 fixture triggers zero warnings and outputs are bitwise identical on vs. off."""
    runner_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_sanity_clean")
    bundle_dir = _prepare_mini_12se1_bundle(tmp_path)

    base_run: dict[str, object] = {
        "bundle_dir": str(bundle_dir),
        "hours": 2,
        "steps_per_hour": 2,
        "dt_sec": 60.0,
        "chem_chunk_size": 9,
        "aero_chunk_z": 1,
        "phot_chunk_y": 1,
        "rtol": 1e-4,
        "atol": 1e-9,
        "ros3_max_steps": 32,
        "vdiff_n_substeps": 2,
        "hadv_n_substeps": 1,
        "hdiff_n_substeps": 1,
        "volinorg_n_substeps": 1,
        "restart_every": 1,
        "no_prefetch": True,
    }

    out_on = tmp_path / "out_on"
    cfg_on = tmp_path / "run_on.json"
    cfg_on.write_text(
        json.dumps({**base_run, "output_dir": str(out_on), "advanced": {"sanity": {"enabled": True}}}),
        encoding="utf-8",
    )
    capsys.readouterr()
    sum_on = runner_mod.main([str(cfg_on)])
    stdout_on = capsys.readouterr().out
    assert "SANITY WARNING" not in stdout_on
    assert len(sum_on["hourly"]) == 2
    for hr in sum_on["hourly"]:
        assert hr["sanity"]["n_warnings"] == 0
        assert hr["sanity"]["max_aerosol_water"] is not None
        assert hr["sanity"]["max_j_mode_m2"] is not None
        assert hr["sanity"]["max_NUMACC"] is not None
        assert hr["sanity"]["max_NUMATKN"] is not None

    out_off = tmp_path / "out_off"
    cfg_off = tmp_path / "run_off.json"
    cfg_off.write_text(
        json.dumps({**base_run, "output_dir": str(out_off), "advanced": {"sanity": {"enabled": False}}}),
        encoding="utf-8",
    )
    sum_off = runner_mod.main([str(cfg_off)])
    stdout_off = capsys.readouterr().out
    assert "SANITY WARNING" not in stdout_off
    for hr in sum_off["hourly"]:
        assert "sanity" not in hr

    # Bitwise identity of ALL saved hourly ACONC/AELMO/DRYDEP and restart checkpoints
    for fname in (
        "aconc_aelmo_hour_0000.npz",
        "aconc_aelmo_hour_0001.npz",
        "restart_hour_0001.npz",
        "restart_hour_0002.npz",
    ):
        with np.load(out_on / fname) as a, np.load(out_off / fname) as b:
            assert set(a.files) == set(b.files), fname
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"Bitwise mismatch in {fname}:{k}")


def test_injected_negative_apoc_after_vdiff_triggers_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Injecting negative APOC immediately after VDIFF triggers warning with value and (lay, row, col)."""
    runner_mod = _load_script_module("scripts/run_12se1_gpu.py", "run_12se1_gpu_sanity_neg")
    bundle_dir = _prepare_mini_12se1_bundle(tmp_path)

    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    aero_map = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
    n_spc = model.mech.n_species
    n_nr = aero_map.n_nr
    apoc_idx = aero_map.aero_table.apoc_idx
    assert apoc_idx >= 0
    # Channel offset of APOCJ in packed transport array: [conc, nr_conc, mass.reshape(n_aer*3), num, srf]
    apoc_j_ch = n_spc + n_nr + apoc_idx * N_MODE + IACC

    target_lay, target_row, target_col = 1, 0, 2
    injected_val = -0.25  # [ug m^-3] (scaled by 1/rho inside packed space -> ~ -0.25 after unpack)

    orig_vdiff_packed = d3._vdiff_3d_packed

    def _buggy_vdiff_packed(conc, ddep, met, *args, **kwargs):
        packed_out, ddep_inc = orig_vdiff_packed(conc, ddep, met, *args, **kwargs)
        rho = d3._get_airdens_3d(met, dtype=packed_out.dtype)
        # Inject negative APOCJ right before vdiff_3d_step unpacks & checks (simulating a VDIFF bug)
        neg_specific = jnp.asarray(injected_val, dtype=packed_out.dtype) / rho[target_lay, target_row, target_col]
        packed_out = packed_out.at[target_lay, target_row, target_col, apoc_j_ch].set(neg_specific)
        return packed_out, ddep_inc

    monkeypatch.setattr(d3, "_vdiff_3d_packed", _buggy_vdiff_packed)

    out_dir = tmp_path / "out_neg_apoc"
    cfg_path = tmp_path / "run_neg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "bundle_dir": str(bundle_dir),
                "output_dir": str(out_dir),
                "hours": 1,
                "steps_per_hour": 2,
                "dt_sec": 60.0,
                "chem_chunk_size": 9,
                "aero_chunk_z": 1,
                "phot_chunk_y": 1,
                "rtol": 1e-4,
                "atol": 1e-9,
                "ros3_max_steps": 32,
                "vdiff_n_substeps": 2,
                "hadv_n_substeps": 1,
                "hdiff_n_substeps": 1,
                "volinorg_n_substeps": 1,
                "no_prefetch": True,
            }
        ),
        encoding="utf-8",
    )

    capsys.readouterr()
    summary = runner_mod.main([str(cfg_path)])
    stdout = capsys.readouterr().out

    # Warning-only: run must complete and write outputs
    assert (out_dir / "aconc_aelmo_hour_0000.npz").is_file()
    assert summary["n_hours"] == 1

    # Warning must be printed at host sync naming quantity, value, count, and (layer, row, col)
    assert "SANITY WARNING:" in stdout
    assert "vdiff negative aero_mass" in stdout
    assert f"(layer={target_lay}, row={target_row}, col={target_col})" in stdout

    srec = summary["hourly"][0]["sanity"]
    assert srec["n_warnings"] >= 1
    vdiff_mass = srec["transport_negatives"]["vdiff"]["aero_mass"]
    assert vdiff_mass["min"] == pytest.approx(injected_val, rel=1e-12)
    assert vdiff_mass["neg_count"] >= 2  # 2 sync steps in the hour
    assert vdiff_mass["cell"] == [target_lay, target_row, target_col]


def test_format_sanity_warnings_all_quantities_and_ebi_halvings() -> None:
    """Every tracked quantity (water, M2, KHETERO groups, NUM*, 5 transport ops, EBI halvings, NaN) formats cleanly."""
    grid_shape = (3, 4, 5)
    nz, ny, nx = grid_shape
    het_names = (
        "HETERO_N2O5IJ",
        "HETERO_SO2O",
        "HETERO_SO2T",
        "HETERO_CLN3_WAJ",
        "HETERO_IEPOXOS",
    )
    cfg = SanityConfig()
    base = zero_sanity_diagnostics(len(het_names))

    def _flat(k: int, j: int, i: int) -> int:
        return k * (ny * nx) + j * nx + i

    t_min = np.full((5, 3), np.inf, dtype=np.float64)
    t_idx = np.zeros((5, 3), dtype=np.int32)
    t_cnt = np.zeros((5, 3), dtype=np.int64)
    # Trigger one negative per transport operator across gas, aero_mass, aero_num
    t_min[OP_VDIFF, 1] = -1.5e-2
    t_idx[OP_VDIFF, 1] = _flat(0, 1, 2)
    t_cnt[OP_VDIFF, 1] = 4
    t_min[OP_GRAV_SETL, 2] = -5.0
    t_idx[OP_GRAV_SETL, 2] = _flat(1, 2, 3)
    t_cnt[OP_GRAV_SETL, 2] = 2
    t_min[OP_HADV, 0] = -1.0e-5
    t_idx[OP_HADV, 0] = _flat(2, 0, 4)
    t_cnt[OP_HADV, 0] = 1
    t_min[OP_ZADV, 1] = -2.0e-4
    t_idx[OP_ZADV, 1] = _flat(1, 3, 1)
    t_cnt[OP_ZADV, 1] = 3
    t_min[OP_HDIFF, 0] = np.nan
    t_idx[OP_HDIFF, 0] = _flat(0, 0, 1)
    t_cnt[OP_HDIFF, 0] = 0

    diag = SanityDiagnostics(
        max_aero_water=jnp.asarray(1.2e12, dtype=jnp.float64),
        max_aero_water_idx=jnp.asarray(_flat(2, 3, 4), dtype=jnp.int32),
        max_j_m2=jnp.asarray(5.0e-1, dtype=jnp.float64),
        max_j_m2_idx=jnp.asarray(_flat(1, 1, 1), dtype=jnp.int32),
        max_khetero=jnp.asarray([2.0, 5.0e4, 5.0e12, 9.0e8, 5.0e19], dtype=jnp.float64),
        max_khetero_idx=jnp.asarray(
            [_flat(0, 0, 2), _flat(0, 1, 3), _flat(1, 0, 0), _flat(2, 2, 2), _flat(0, 3, 4)],
            dtype=jnp.int32,
        ),
        max_numacc=jnp.asarray(9.0e11, dtype=jnp.float64),
        max_numacc_idx=jnp.asarray(_flat(2, 1, 0), dtype=jnp.int32),
        max_numatkn=jnp.asarray(2.0e12, dtype=jnp.float64),
        max_numatkn_idx=jnp.asarray(_flat(0, 2, 1), dtype=jnp.int32),
        trans_neg_min=jnp.asarray(t_min),
        trans_neg_idx=jnp.asarray(t_idx),
        trans_neg_count=jnp.asarray(t_cnt),
        ebi_max_nbkups_idx=jnp.asarray(_flat(1, 2, 4), dtype=jnp.int32),
    )
    ebi_diag = EBIStepDiagnostics(
        total_iterations=jnp.asarray(100, dtype=jnp.int64),
        max_iterations=jnp.asarray(40, dtype=jnp.int32),
        max_nbkups=jnp.asarray(9, dtype=jnp.int32),
        failed_cells=jnp.asarray(0, dtype=jnp.int32),
        extra_minutes_total=jnp.asarray(0.0, dtype=jnp.float64),
        max_extra_minutes=jnp.asarray(0.0, dtype=jnp.float64),
        cells_with_extra_min=jnp.asarray(0, dtype=jnp.int32),
    )

    lines, rec = format_sanity_warnings(
        diag, cfg, grid_shape=grid_shape, het_names=het_names, ebi_diag=ebi_diag, hour=7
    )
    joined = "\n".join(lines)
    assert "[Hour 0007] SANITY WARNING:" in joined
    assert "max aerosol_water = 1.200e+12 ug/m3" in joined and "(layer=2, row=3, col=4)" in joined
    assert "max j_mode_m2 = 5.000e-01 m2/m3" in joined and "(layer=1, row=1, col=1)" in joined
    assert "max NUMACC = 9.000e+11 #/m3" in joined and "(layer=2, row=1, col=0)" in joined
    assert "max NUMATKN = 2.000e+12 #/m3" in joined and "(layer=0, row=2, col=1)" in joined
    assert "max khetero[HETERO_N2O5IJ] (n2o5)" in joined and "(layer=0, row=0, col=2)" in joined
    assert "max khetero[HETERO_SO2O] (so2)" in joined and "(layer=0, row=1, col=3)" in joined
    assert "max khetero[HETERO_SO2T] (so2_tmi)" in joined and "(layer=1, row=0, col=0)" in joined
    assert "max khetero[HETERO_CLN3_WAJ] (other)" in joined and "(layer=2, row=2, col=2)" in joined
    assert "max khetero[HETERO_IEPOXOS] (branching)" in joined and "(layer=0, row=3, col=4)" in joined
    assert "vdiff negative aero_mass min = -1.500e-02 ug/m3" in joined and "count=4" in joined
    assert "grav_setl negative aero_num min = -5.000e+00 #/m3" in joined and "count=2" in joined
    assert "hadv negative gas min = -1.000e-05 ppmV" in joined and "count=1" in joined
    assert "zadv negative aero_mass min = -2.000e-04 ug/m3" in joined and "count=3" in joined
    assert "hdiff negative gas min = nan ppmV" in joined and "(layer=0, row=0, col=1)" in joined
    assert "max ebi_halvings (NBKUPS) = 9 (> 5) at (layer=1, row=2, col=4)" in joined
    assert rec["n_warnings"] == 15

    # Clean baseline produces zero warnings
    clean_lines, clean_rec = format_sanity_warnings(
        base, cfg, grid_shape=grid_shape, het_names=het_names, hour=0
    )
    assert clean_lines == []
    assert clean_rec["n_warnings"] == 0


def test_stop_gradient_and_ebi_bitwise_identity(tmp_path: Path) -> None:
    """Sanity checks are a no-op under jax.grad / jax.jvp / HVP and bitwise identical under EBI & ROS3."""
    from types import SimpleNamespace
    from cmaq_jax.aero import AeroState
    from cmaq_jax.sanity import (
        compute_aero_sanity_scalars,
        compute_khetero_sanity,
        compute_transport_neg_packed,
        compute_transport_neg_unpacked,
    )

    # 1. Direct AD/JVP/HVP zero-flow test on all sanity reduction primitives
    rng = np.random.default_rng(0)
    conc_t = jnp.asarray(rng.uniform(-0.1, 1.0, size=(2, 2, 2, 4)), dtype=jnp.float64)
    mass_t = jnp.asarray(rng.uniform(-0.1, 1.0, size=(2, 2, 2, 5, 3)), dtype=jnp.float64)
    num_t = jnp.asarray(rng.uniform(-0.1, 1.0, size=(2, 2, 2, 3)), dtype=jnp.float64)
    srf_t = jnp.ones((2, 2, 2, 3), dtype=jnp.float64) * 1.0e-5
    khet_t = jnp.asarray(rng.uniform(0.0, 10.0, size=(2, 2, 2, 6)), dtype=jnp.float64)
    m2_t = jnp.asarray(rng.uniform(0.0, 1e-4, size=(2, 2, 2)), dtype=jnp.float64)
    rhoj_t = jnp.ones((2, 2, 2), dtype=jnp.float64) * 1.2
    jac_t = jnp.ones((2, 2, 2), dtype=jnp.float64) * 1.0
    fake_tbl = SimpleNamespace(ah2o_idx=0, aorgh2o_idx=1)

    def _sanity_sum(c, m, n, kh, m2):
        aero_st = AeroState(mass=m, num=n, srf=srf_t)
        s1 = compute_transport_neg_unpacked(c, None, aero_st)
        packed = jnp.concatenate([c, m.reshape(2, 2, 2, 15), n], axis=-1)
        s2 = compute_transport_neg_packed(
            packed,
            rhoj_t,
            jac_t,
            n_spc=4,
            n_nr=0,
            n_aerospc=5,
            has_nr=False,
            has_aero=True,
        )
        a_out = compute_aero_sanity_scalars(fake_tbl, aero_st, wet_m2_j=m2)
        kh_max, _ = compute_khetero_sanity(kh)
        return (
            jnp.sum(s1.min_val)
            + jnp.sum(s2.min_val)
            + a_out[0]
            + a_out[2]
            + a_out[4]
            + a_out[6]
            + jnp.sum(kh_max)
        )

    grads = jax.grad(_sanity_sum, argnums=(0, 1, 2, 3, 4))(conc_t, mass_t, num_t, khet_t, m2_t)
    for g in grads:
        np.testing.assert_array_equal(np.asarray(g), np.zeros_like(np.asarray(g)))

    primals = (conc_t, mass_t, num_t, khet_t, m2_t)
    tangents = tuple(jnp.ones_like(x) for x in primals)
    _, d_san = jax.jvp(_sanity_sum, primals, tangents)
    assert float(d_san) == 0.0

    # 2. Full 3D EBI bitwise identity + AD/JVP/HVP invariance on mini 12SE1 fixture
    import dataclasses

    bundle_dir = _prepare_mini_12se1_bundle(tmp_path)
    model = CB6r5Model.from_mechanism("cb6r5_ae7_aq")
    aero_map = build_aero_mech_map(model.mech, mech_name="cb6r5_ae7_aq")
    loader = HourlyBundleLoader(bundle_dir, n_spc=model.mech.n_species, prefetch=False)
    state0 = loader.init_state
    nz, ny, nx = state0.conc.shape[:3]
    rj_const = jnp.full((nz, ny, nx, len(model.mech.photab)), 1.0e-4, dtype=jnp.float64)
    met0 = dataclasses.replace(loader.load_hour(0), rj=rj_const)
    met1 = dataclasses.replace(loader.load_hour(1), rj=rj_const)
    grid = loader.grid
    o3_idx = model.mech.species_index["O3"]

    common = dict(
        met_end=met1,
        dt_sec=60.0,
        ros3_config=ROS3Config(rtol=1e-4, atol=1e-9, max_steps=16),
        sparse_pattern=model.sparse_lu,
        chem_chunk_size=18,
        vdiff_n_substeps=1,
        hadv_n_substeps=1,
        hdiff_n_substeps=1,
        volinorg_n_substeps=1,
        aero_map=aero_map,
        enable_aero=True,
        enable_grav_setl=True,
        aero_chunk_z=3,
        enable_inline_phot=False,
        enable_cldproc=False,
        return_ros3_diagnostics=True,
    )

    out_ebi_off = jax.jit(
        lambda s: run_3d_hour(
            model.rtab,
            model.ktab,
            s,
            met0,
            grid,
            n_steps=2,
            chem_solver="ebi",
            return_sanity_diagnostics=False,
            **common,
        )
    )(state0)
    out_ebi_on = jax.jit(
        lambda s: run_3d_hour(
            model.rtab,
            model.ktab,
            s,
            met0,
            grid,
            n_steps=2,
            chem_solver="ebi",
            return_sanity_diagnostics=True,
            **common,
        )
    )(state0)
    assert out_ebi_off.sanity_diag is None
    assert out_ebi_on.sanity_diag is not None
    assert out_ebi_on.ebi_diag is not None
    for a_leaf, b_leaf in zip(
        jax.tree_util.tree_leaves(out_ebi_off.state_end),
        jax.tree_util.tree_leaves(out_ebi_on.state_end),
    ):
        np.testing.assert_array_equal(np.asarray(a_leaf), np.asarray(b_leaf))
    np.testing.assert_array_equal(np.asarray(out_ebi_off.aconc), np.asarray(out_ebi_on.aconc))

    # 3. AD / DDM / HVP no-op: jax.grad and jax.jvp (with aero) + HVP (gas+transport) match bitwise
    def _loss_aero(conc_arr, *, with_sanity: bool) -> jax.Array:
        st = state0.__class__(**{**state0.__dict__, "conc": conc_arr})
        out = run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            met0,
            grid,
            n_steps=1,
            chem_solver="ros3",
            return_sanity_diagnostics=with_sanity,
            **common,
        )
        return jnp.sum(out.aconc[..., o3_idx])

    tangent = jnp.zeros_like(state0.conc).at[..., o3_idx].set(1.0e-3)
    p_off, d_off = jax.jit(lambda c: jax.jvp(lambda x: _loss_aero(x, with_sanity=False), (c,), (tangent,)))(state0.conc)
    p_on, d_on = jax.jit(lambda c: jax.jvp(lambda x: _loss_aero(x, with_sanity=True), (c,), (tangent,)))(state0.conc)
    np.testing.assert_array_equal(np.asarray(p_off), np.asarray(p_on))
    np.testing.assert_array_equal(np.asarray(d_off), np.asarray(d_on))

    g_off = jax.jit(jax.grad(lambda c: _loss_aero(c, with_sanity=False)))(state0.conc)
    g_on = jax.jit(jax.grad(lambda c: _loss_aero(c, with_sanity=True)))(state0.conc)
    np.testing.assert_array_equal(np.asarray(g_off), np.asarray(g_on))

    common_gas = {**common, "enable_aero": False, "enable_grav_setl": False, "aero_map": None}

    def _loss_gas(conc_arr, *, with_sanity: bool) -> jax.Array:
        st = state0.__class__(**{**state0.__dict__, "conc": conc_arr})
        out = run_3d_hour(
            model.rtab,
            model.ktab,
            st,
            met0,
            grid,
            n_steps=1,
            chem_solver="ros3",
            return_sanity_diagnostics=with_sanity,
            **common_gas,
        )
        return jnp.sum(out.aconc[..., o3_idx])

    _, hvp_off = jax.jit(lambda c: jax.jvp(jax.grad(lambda x: _loss_gas(x, with_sanity=False)), (c,), (tangent,)))(
        state0.conc
    )
    _, hvp_on = jax.jit(lambda c: jax.jvp(jax.grad(lambda x: _loss_gas(x, with_sanity=True)), (c,), (tangent,)))(
        state0.conc
    )
    np.testing.assert_array_equal(np.asarray(hvp_off), np.asarray(hvp_on))
