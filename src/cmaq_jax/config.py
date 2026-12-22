"""YAML / JSON configuration loading and schema validation for CMAQ-JAX workflows.

Supports both:
  1. **Standalone single-stage YAML/JSON files** (e.g. one YAML for preprocessing,
     one YAML for simulation).
  2. **Unified multi-stage YAML/JSON files** (containing top-level ``preprocess``,
     ``run``, ``evaluate``, and/or ``verify`` sections, plus optional ``shared``).

One level (or nested levels) of grouping subsections (e.g., ``restart:``,
``physics:``, ``deposition:``, ``emissions:``, ``solver:``, ``chunking:``,
``sensitivity:``) inside a stage section are automatically flattened to match
canonical ``snake_case`` option names (with ``-`` normalized to ``_``). Unknown
keys raise a descriptive ``ValueError`` immediately.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .obs.batch import ObservationsConfig
from .sanity import SanityConfig

KNOWN_SECTIONS: tuple[str, ...] = ("preprocess", "run", "evaluate", "verify", "inversion", "twin")
_SHARED_KEYS: tuple[str, ...] = ("shared", "common")
# Structured nested YAML blocks preserved as mappings (not flattened into top-level keys)
_NESTED_STRUCTURED_KEYS: frozenset[str] = frozenset({"sanity", "observations"})

# Section-scoped positive/legacy YAML key aliases:
#   alias_key -> (canonical_dest, invert_bool)
# Allows clean positive CMAQ-style YAML keys (`beis4: true`, `aero: true`,
# `sfc_hono: true`, `prefetch: true`, `checkpoint_chunks: auto`) while keeping
# older `disable_*` / `enable_*` / `no_*` keys backward-compatible.
_SECTION_KEY_ALIASES: dict[str, dict[str, tuple[str, bool]]] = {
    "preprocess": {
        "abflux": ("enable_abflux", False),
        "bidi_fert_nh3": ("no_bidi_fert_nh3", True),
        "beis4": ("disable_beis4", True),
        "beis4_per_step": ("beis4_hourly", True),
        "stage_gas_per_step": ("stage_gas_hourly", True),
        "soil_no": ("disable_soil_no", True),
        "pt3d": ("disable_pt3d", True),
        "ssemis": ("disable_ssemis", True),
        "mgemis": ("disable_mgemis", True),
        "ltng": ("disable_ltng", True),
        "wbdust": ("enable_wbdust", False),
        "brown_veg": ("disable_brown_veg", True),
        "pvo3": ("enable_pvo3", False),
        "cldproc": ("disable_cldproc", True),
    },
    "run": {
        "aero": ("disable_aero", True),
        "grav_setl": ("disable_grav_setl", True),
        "pvo3": ("disable_pvo3", True),
        "cldproc": ("disable_cldproc", True),
        "phot_cloud_optics": ("disable_phot_cloud_optics", True),
        "phot_acm_cloud": ("disable_phot_acm_cloud", True),
        "online_aero_depv": ("disable_online_aero_depv", True),
        "abflux": ("disable_abflux", True),
        "sfc_hono": ("enable_sfc_hono", False),
        "prefetch": ("no_prefetch", True),
        "no_checkpoint_chunks": ("checkpoint_chunks", True),
        "no_checkpoint_operators": ("checkpoint_operators", True),
    },
    "verify": {
        "aero": ("disable_aero", True),
        "grav_setl": ("disable_grav_setl", True),
        "pvo3": ("disable_pvo3", True),
        "cldproc": ("disable_cldproc", True),
        "phot_cloud_optics": ("disable_phot_cloud_optics", True),
        "phot_acm_cloud": ("disable_phot_acm_cloud", True),
        "online_aero_depv": ("disable_online_aero_depv", True),
        "abflux": ("disable_abflux", True),
        "sfc_hono": ("enable_sfc_hono", False),
        "prefetch": ("no_prefetch", True),
        "no_checkpoint_chunks": ("checkpoint_chunks", True),
        "no_checkpoint_operators": ("checkpoint_operators", True),
    },
    "evaluate": {
        "plots": ("no_plots", True),
    },
}


def parse_int_or_auto(val: Any) -> int | str:
    """Coerce an integer chunk size or ``'auto'``."""
    if isinstance(val, bool):
        raise ValueError(f"Expected integer or 'auto', got boolean {val!r}.")
    if isinstance(val, str):
        s = val.strip().lower()
        if s == "auto":
            return "auto"
        return int(s)
    return int(val)


def parse_bool_or_auto(val: Any) -> bool | str:
    """Coerce a strict YAML 1.2 boolean (true/false) or ``'auto'``."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip().lower() == "auto":
        return "auto"
    raise ValueError(
        f"Expected boolean (true/false) or 'auto', got {val!r} ({type(val).__name__})."
    )


# Keys removed from the config schema, with what to do instead (reported instead of "unknown key").
_REMOVED_KEYS: dict[str, str] = {
    "cmaq_iso_compat": (
        "`cmaq_iso_compat` was removed. ISORROPIA II's CALCM8 sequential sodium allocation is now always "
        "used (as in CMAQ v6.0 and GEOS-Chem). Use `isorropia_sulfate_poor: cmaq | exact` (default: cmaq) "
        "to switch forward O7 between CMAQ v6.0 CALCO7 (isofwd.f:7285-7520) and exact simultaneous equilibrium, and "
        "`isorropia_reverse_bugfix: true` to fix CMAQ v6.0's reverse-mode (coarse) ISORROPIA bug (default "
        "false reproduces CMAQ v6.0). Delete the `cmaq_iso_compat` line."
    ),
}


def _removed_key_message(keys: Sequence[str]) -> str:
    msgs = [_REMOVED_KEYS[k] for k in keys if k in _REMOVED_KEYS]
    return (" " + " ".join(msgs)) if msgs else ""


def _resolve_section_aliases(
    raw_flat: Mapping[str, Any],
    *,
    section: str,
    actions_by_dest: Mapping[str, argparse.Action],
    strict: bool,
) -> dict[str, Any]:
    """Translate positive/legacy aliases into canonical ``actions_by_dest`` keys."""
    aliases = _SECTION_KEY_ALIASES.get(section, {})
    resolved: dict[str, Any] = {}
    origin_key: dict[str, str] = {}

    for k, v in raw_flat.items():
        # Section aliases win over a same-named parser dest: `pt3d: true` is the
        # module toggle (-> disable_pt3d), never the explicit PT3D stream list.
        if k in aliases and aliases[k][0] in actions_by_dest:
            dest, invert = aliases[k]
        elif k in actions_by_dest:
            dest, invert = k, False
        else:
            if strict:
                resolved[k] = v  # Keep so unknown-key validator reports it cleanly
            continue

        if dest in resolved:
            raise ValueError(
                f"Conflicting config keys {origin_key[dest]!r} and {k!r} in section={section!r} "
                f"(both control {dest!r}). Specify only one."
            )

        if invert:
            if v is None:
                raise ValueError(
                    f"Config key {k!r} cannot be blank/null; specify true or false, "
                    "or omit the key to use the default."
                )
            elif isinstance(v, bool):
                eff_v = not v
            else:
                raise ValueError(
                    f"Config key {k!r} expects a boolean (true/false), got {v!r} ({type(v).__name__})."
                )
        else:
            eff_v = v

        resolved[dest] = eff_v
        origin_key[dest] = k

    return resolved


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML (``.yaml``/``.yml``) or JSON (``.json``) config file.

    Args:
        path: Path to the configuration file.

    Returns:
        Top-level mapping parsed from the file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ImportError: If a YAML file is requested without ``pyyaml`` installed.
        ValueError: If the file extension is unsupported or root is not a mapping.
    """
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    suffix = cfg_path.suffix.lower()
    text = cfg_path.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import re
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML config files. "
                "Install it with `pip install pyyaml` or use a `.json` config file."
            ) from exc

        class _YAML12BoolSafeLoader(yaml.SafeLoader):
            """SafeLoader using YAML 1.2 boolean rules so chemical species like `NO` stay strings."""

        # Give the subclass its own resolver table: editing the inherited dict in place would
        # strip boolean parsing from the global yaml.SafeLoader for the rest of the process.
        _YAML12BoolSafeLoader.yaml_implicit_resolvers = {
            ch: list(resolvers) for ch, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
        }

        # Replace YAML 1.1 implicit bool resolver (which turns bare `NO` into False!)
        # with YAML 1.2 booleans (true/false only).
        for ch, resolvers in list(_YAML12BoolSafeLoader.yaml_implicit_resolvers.items()):
            _YAML12BoolSafeLoader.yaml_implicit_resolvers[ch] = [
                (tag, regex) for tag, regex in resolvers if tag != "tag:yaml.org,2002:bool"
            ]
        _YAML12BoolSafeLoader.add_implicit_resolver(
            "tag:yaml.org,2002:bool",
            re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
            list("tTfF"),
        )
        data = yaml.load(text, Loader=_YAML12BoolSafeLoader)
    else:
        raise ValueError(
            f"Unsupported config format {suffix!r} for {cfg_path}; "
            "expected `.yaml`, `.yml`, or `.json`."
        )

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration root in {cfg_path} must be a mapping/object, "
            f"got {type(data).__name__}."
        )
    return data


def _flatten_mapping(mapping: Mapping[str, Any], *, context: str) -> dict[str, Any]:
    """Flatten nested grouping dicts (e.g. ``physics:``, ``solver:``) into flat keys."""
    flat: dict[str, Any] = {}
    for raw_key, val in mapping.items():
        key = str(raw_key).strip().replace("-", "_")
        if key in _NESTED_STRUCTURED_KEYS:
            if key in flat:
                raise ValueError(f"Duplicate config key {key!r} encountered under {context}.")
            flat[key] = dict(val) if isinstance(val, Mapping) else val
        elif isinstance(val, Mapping):
            sub = _flatten_mapping(val, context=f"{context}.{key}")
            for sk, sv in sub.items():
                if sk in flat:
                    raise ValueError(
                        f"Duplicate config key {sk!r} encountered under {context}.{key}."
                    )
                flat[sk] = sv
        else:
            if key in flat:
                raise ValueError(f"Duplicate config key {key!r} encountered under {context}.")
            flat[key] = val
    return flat


def _extract_run_sanity_config(
    shared_flat: dict[str, Any],
    sec_flat: dict[str, Any],
    *,
    section: str,
) -> SanityConfig | None:
    """Pop and validate YAML-only ``sanity:`` block for ``section == 'run'``."""
    if section != "run":
        return None
    has_shared = "sanity" in shared_flat
    has_sec = "sanity" in sec_flat
    shared_val = shared_flat.pop("sanity", None) if has_shared else None
    sec_val = sec_flat.pop("sanity", None) if has_sec else None
    if has_shared and shared_val is not None and not isinstance(shared_val, Mapping):
        raise ValueError(
            f"Config block 'sanity' must be a mapping, got {type(shared_val).__name__}."
        )
    if has_sec and sec_val is not None and not isinstance(sec_val, Mapping):
        raise ValueError(
            f"Config block 'sanity' must be a mapping, got {type(sec_val).__name__}."
        )
    if shared_val is not None and sec_val is not None:
        merged = dict(shared_val)
        merged.update(sec_val)
        return SanityConfig.from_mapping(merged)
    if sec_val is not None:
        return SanityConfig.from_mapping(sec_val)
    if shared_val is not None:
        return SanityConfig.from_mapping(shared_val)
    return SanityConfig()


def _extract_run_observations_config(
    raw: Mapping[str, Any],
    shared_flat: dict[str, Any],
    sec_flat: dict[str, Any],
    *,
    section: str,
) -> ObservationsConfig | None:
    """Pop and validate YAML-only ``observations:`` block for ``section == 'run'``.

    When ``section != 'run'``, silently ignores a ``shared.observations`` block so
    unified multi-stage configs can share ``observations:`` cleanly while still
    rejecting ``observations:`` placed inside unrelated sections.
    """
    if section != "run":
        shared_flat.pop("observations", None)
        return None
    has_shared = "observations" in shared_flat
    has_sec = "observations" in sec_flat
    shared_val = shared_flat.pop("observations", None) if has_shared else None
    sec_val = sec_flat.pop("observations", None) if has_sec else None
    top_val = None
    if not has_sec and not has_shared and "observations" in raw:
        is_multi_stage = any(k in raw for k in (*KNOWN_SECTIONS, *_SHARED_KEYS))
        if is_multi_stage:
            top_val = raw.get("observations")

    for label, val in (("shared.observations", shared_val), ("run.observations", sec_val), ("observations", top_val)):
        if val is not None and not isinstance(val, Mapping):
            raise ValueError(f"Config block {label!r} must be a mapping, got {type(val).__name__}.")

    if shared_val is not None and sec_val is not None:
        merged = dict(shared_val)
        merged.update(sec_val)
        return ObservationsConfig.from_mapping(merged)
    if sec_val is not None:
        return ObservationsConfig.from_mapping(sec_val)
    if shared_val is not None:
        return ObservationsConfig.from_mapping(shared_val)
    if top_val is not None:
        return ObservationsConfig.from_mapping(top_val)
    return None


def extract_section_config(raw: Mapping[str, Any], section: str) -> dict[str, Any]:
    """Extract and flatten config values for a workflow ``section``.

    Supports:
      1. Unified multi-stage config files with top-level keys among
         ``("preprocess", "run", "evaluate", "verify")`` (plus optional
         ``shared``/``common`` defaults applied only for keys valid in that stage).
      2. Flat single-stage config files (no top-level stage section keys).

    Args:
        raw: Top-level parsed config dictionary.
        section: Target stage name (e.g. ``"preprocess"``, ``"run"``,
            ``"evaluate"``, or ``"verify"``).

    Returns:
        Flattened dictionary of option key -> raw value for ``section``.
    """
    is_multi_stage = any(k in raw for k in (*KNOWN_SECTIONS, *_SHARED_KEYS))
    if not is_multi_stage:
        return _flatten_mapping(raw, context=section)

    merged: dict[str, Any] = {}
    if section in raw:
        sec_val = raw[section]
        if sec_val is not None:
            if not isinstance(sec_val, Mapping):
                raise ValueError(
                    f"Config section {section!r} must be a mapping, got {type(sec_val).__name__}."
                )
            merged.update(_flatten_mapping(sec_val, context=section))
    return merged


def _extract_shared_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Extract optional top-level ``shared``/``common`` mapping."""
    shared: dict[str, Any] = {}
    for sk in _SHARED_KEYS:
        if sk in raw and raw[sk] is not None:
            if not isinstance(raw[sk], Mapping):
                raise ValueError(
                    f"Config section {sk!r} must be a mapping, got {type(raw[sk]).__name__}."
                )
            shared.update(_flatten_mapping(raw[sk], context=sk))
    return shared


def _coerce_value_for_action(
    key: str,
    val: Any,
    action: argparse.Action,
) -> Any:
    """Validate and coerce a config value according to an argparse ``Action``."""
    if val is None:
        if action.default is not None:
            raise ValueError(
                f"Config key {key!r} cannot be blank/null; provide a valid value "
                f"(default: {action.default!r}) or omit the key."
            )
        return None

    # Boolean store_true / store_false / BooleanOptionalAction flags
    if isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse.BooleanOptionalAction,
        ),
    ):
        if not isinstance(val, bool):
            raise ValueError(
                f"Config key {key!r} expects a boolean (true/false), got {val!r} ({type(val).__name__})."
            )
        return val

    # Multi-value arguments (e.g. nargs="+" or action="append" like emis/pt3d)
    if action.nargs in ("+", "*") or isinstance(action, argparse._AppendAction):
        items = val if isinstance(val, list) else [val]
        if action.type is not None:
            coerced = [action.type(x) for x in items]
        else:
            coerced = list(items)
        return coerced

    # Comma-separated string flags (allow convenient YAML lists like [NO, NO2, SO2, NH3])
    if action.type is str and isinstance(val, list):
        coerced_val: Any = ",".join(str(x) for x in val)
    elif action.type is Path:
        if isinstance(val, str) and not val.strip():
            raise ValueError(
                f"Config key {key!r} cannot be an empty path string; provide a path or set it to null."
            )
        coerced_val = Path(val)
    elif action.type is int:
        if isinstance(val, bool):
            raise ValueError(f"Config key {key!r} expects an integer, got boolean {val!r}.")
        coerced_val = int(val)
    elif action.type is float:
        if isinstance(val, bool):
            raise ValueError(f"Config key {key!r} expects a float, got boolean {val!r}.")
        coerced_val = float(val)
    elif action.type is not None:
        coerced_val = action.type(val)
    else:
        coerced_val = val

    if action.choices is not None and coerced_val not in action.choices:
        raise ValueError(
            f"Config key {key!r} has invalid value {coerced_val!r}; "
            f"allowed choices: {tuple(action.choices)}."
        )
    return coerced_val


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    section: str,
    required_fields: Sequence[str] = (),
) -> argparse.Namespace:
    """Parse CLI args with optional ``--config`` YAML/JSON defaults.

    Precedence: ``parser defaults < shared config < section config < explicit CLI flags``.

    Args:
        parser: Configured ``argparse.ArgumentParser`` (must include ``--config``).
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
        section: Stage section name (``"preprocess"``, ``"run"``, ``"evaluate"``, ``"verify"``).
        required_fields: Argument ``dest`` names that must be non-``None`` after
            merging config file and CLI flags.

    Returns:
        Resolved ``argparse.Namespace``.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args(argv)

    sanity_cfg: SanityConfig | None = SanityConfig() if section == "run" else None
    obs_cfg: ObservationsConfig | None = None

    if known.config is not None:
        raw = load_config_file(known.config)
        actions_by_dest: dict[str, argparse.Action] = {
            a.dest: a for a in parser._actions if a.dest not in ("help", "config")
        }

        shared_extracted = _extract_shared_config(raw)
        sec_extracted = extract_section_config(raw, section)
        sanity_cfg = _extract_run_sanity_config(shared_extracted, sec_extracted, section=section)
        obs_cfg = _extract_run_observations_config(
            raw, shared_extracted, sec_extracted, section=section
        )

        # Apply matching shared keys first (non-matching shared keys are ignored so
        # one unified config can share paths like bundle_dir/cache_dir across stages)
        shared_raw = _resolve_section_aliases(
            shared_extracted,
            section=section,
            actions_by_dest=actions_by_dest,
            strict=False,
        )
        coerced_defaults: dict[str, Any] = {}
        for k, v in shared_raw.items():
            if k in actions_by_dest:
                coerced_defaults[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

        # Apply section-specific keys with strict validation against parser flags
        sec_raw = _resolve_section_aliases(
            sec_extracted,
            section=section,
            actions_by_dest=actions_by_dest,
            strict=True,
        )
        unknown_keys = sorted(k for k in sec_raw if k not in actions_by_dest)
        if unknown_keys:
            raise ValueError(
                f"Unknown config key(s) in {known.config} (section={section!r}): "
                f"{unknown_keys}.{_removed_key_message(unknown_keys)} Run with `--help` to see supported options."
            )
        for k, v in sec_raw.items():
            coerced_defaults[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

        parser.set_defaults(**coerced_defaults)

    args = parser.parse_args(argv)
    if sanity_cfg is not None:
        args.sanity = sanity_cfg
    if section == "run":
        args.observations = obs_cfg

    missing = [f for f in required_fields if getattr(args, f, None) is None]
    if missing:
        flags = ", ".join("--" + f.replace("_", "-") for f in missing)
        parser.error(
            f"the following arguments are required (via CLI or --config): {flags}"
        )
    return args


def build_yaml_cli_parser(
    *,
    description: str,
    section: str,
    template_hint: str | None = None,
) -> argparse.ArgumentParser:
    """Build a minimal CLI parser accepting ONLY a YAML/JSON configuration file."""
    epilog = (
        f"All `{section}` options are configured inside the YAML/JSON file "
        f"(either a standalone file or a unified multi-stage config containing a `{section}:` section)."
    )
    if template_hint:
        epilog += f" See {template_hint} for a documented template."
    p = argparse.ArgumentParser(description=description, epilog=epilog)
    p.add_argument(
        "config_pos",
        nargs="?",
        type=Path,
        default=None,
        metavar="CONFIG.yaml",
        help="Path to a YAML (.yaml/.yml) or JSON (.json) configuration file.",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        dest="config_opt",
        metavar="CONFIG.yaml",
        help="Path to a YAML (.yaml/.yml) or JSON (.json) configuration file.",
    )
    return p


def load_config_namespace(
    config_path: str | Path,
    schema_parser: argparse.ArgumentParser,
    *,
    section: str,
    required_fields: Sequence[str] = (),
) -> argparse.Namespace:
    """Load, validate, and coerce a YAML/JSON config file against ``schema_parser``."""
    cfg_path = Path(config_path)
    raw = load_config_file(cfg_path)
    actions_by_dest: dict[str, argparse.Action] = {
        a.dest: a for a in schema_parser._actions if a.dest not in ("help", "config")
    }

    # Start from schema defaults
    values: dict[str, Any] = {
        dest: schema_parser.get_default(dest) for dest in actions_by_dest
    }
    values["config"] = cfg_path

    shared_extracted = _extract_shared_config(raw)
    sec_extracted = extract_section_config(raw, section)
    sanity_cfg = _extract_run_sanity_config(shared_extracted, sec_extracted, section=section)
    if sanity_cfg is not None:
        values["sanity"] = sanity_cfg
    obs_cfg = _extract_run_observations_config(
        raw, shared_extracted, sec_extracted, section=section
    )
    if section == "run":
        values["observations"] = obs_cfg

    # Apply matching shared keys first (for unified multi-stage configs)
    shared_raw = _resolve_section_aliases(
        shared_extracted,
        section=section,
        actions_by_dest=actions_by_dest,
        strict=False,
    )
    for k, v in shared_raw.items():
        if k in actions_by_dest:
            values[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

    # Apply section-specific keys with strict validation
    sec_raw = _resolve_section_aliases(
        sec_extracted,
        section=section,
        actions_by_dest=actions_by_dest,
        strict=True,
    )
    unknown_keys = sorted(k for k in sec_raw if k not in actions_by_dest)
    if unknown_keys:
        valid_sample = ", ".join(sorted(actions_by_dest.keys()))
        raise ValueError(
            f"Unknown config key(s) in {cfg_path} (section={section!r}): "
            f"{unknown_keys}.{_removed_key_message(unknown_keys)} Valid keys: {valid_sample}"
        )
    for k, v in sec_raw.items():
        values[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

    args = argparse.Namespace(**values)
    missing = [f for f in required_fields if getattr(args, f, None) is None]
    if missing:
        keys_str = ", ".join(missing)
        raise ValueError(
            f"Missing required config key(s) in {cfg_path} (section={section!r}): {keys_str}"
        )
    return args


def parse_yaml_only_config(
    schema_parser: argparse.ArgumentParser,
    argv: Sequence[str] | str | Path | None = None,
    *,
    section: str,
    required_fields: Sequence[str] = (),
    description: str | None = None,
    template_hint: str | None = None,
) -> argparse.Namespace:
    """Parse a strict YAML-only CLI (accepting only ``CONFIG.yaml`` or ``--config CONFIG.yaml``).

    All workflow parameters must live in the YAML/JSON file; passing per-option
    ``--flag`` arguments on the command line is rejected cleanly to eliminate
    CLI-vs.-YAML ambiguity.
    """
    if isinstance(argv, (str, Path)):
        argv_list: Sequence[str] | None = [str(argv)]
    else:
        argv_list = argv

    cli_parser = build_yaml_cli_parser(
        description=description or (schema_parser.description or f"Run CMAQ-JAX `{section}` stage."),
        section=section,
        template_hint=template_hint,
    )
    cli_args = cli_parser.parse_args(argv_list)
    if cli_args.config_pos is not None and cli_args.config_opt is not None:
        cli_parser.error("Specify the config file either positionally or via --config, not both.")
    cfg_path = cli_args.config_opt if cli_args.config_opt is not None else cli_args.config_pos
    if cfg_path is None:
        cli_parser.error(
            "A YAML/JSON configuration file is required (e.g. `CONFIG.yaml` or `--config CONFIG.yaml`)."
        )
    return load_config_namespace(
        cfg_path,
        schema_parser,
        section=section,
        required_fields=required_fields,
    )


def _json_safe(obj: Any) -> Any:
    """Convert Path / dataclasses / numpy scalars / tuples to JSON-serializable primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


def save_resolved_config(
    out_dir: str | Path,
    *,
    section: str,
    args: argparse.Namespace,
) -> Path:
    """Write the effective merged configuration to ``<out_dir>/resolved_config.json``.

    Args:
        out_dir: Output directory for the run.
        section: Workflow section name (``"preprocess"``, ``"run"``, etc.).
        args: Resolved ``argparse.Namespace``.

    Returns:
        Path to the written ``resolved_config.json``.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "section": section,
        "config_file": str(args.config) if getattr(args, "config", None) is not None else None,
        "options": _json_safe(
            {k: v for k, v in sorted(vars(args).items()) if k != "config"}
        ),
    }
    target = out_path / "resolved_config.json"
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def format_cmaq_jax_banner(subtitle: str | None = None) -> str:
    """Return the startup ASCII banner for CMAQ-JAX workflow scripts."""
    from cmaq_jax import __version__

    rule = "=" * 72
    lines = [
        rule,
        r"     ____  __  __    _      ___                _     _    __  __  ",
        r"    / ___||  \/  |  / \    / _ \              | |   / \   \ \/ /  ",
        r"   | |    | |\/| | / _ \  | | | |   ____   _  | |  / _ \   \  /   ",
        r"   | |___ | |  | |/ ___ \ | |_| |  |____| | |_| | / ___ \  /  \   ",
        r"    \____||_|  |_/_/   \_\ \__\_\          \___/ /_/   \_\/_/\_\  ",
        rule,
        f"  CMAQ-JAX v{__version__}" + (f"  |  {subtitle}" if subtitle else ""),
        rule,
    ]
    return "\n".join(lines)
