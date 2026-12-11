"""YAML / JSON configuration loading and CLI merging for CMAQ-JAX workflows.

Supports both unified multi-stage configuration files (containing top-level
``preprocess``, ``run``, ``evaluate``, and/or ``verify`` sections) and
single-stage configuration files in either YAML (``.yaml`` / ``.yml``) or
JSON (``.json``) format.

Precedence order:
    ``built-in parser defaults < --config file < explicit CLI flags``

One level of grouping subsections (e.g., ``physics:``, ``solver:``,
``chunking:``, ``sensitivity:``, ``paths:``) inside a stage section is
automatically flattened to match flat CLI argument names (with ``-`` normalized
to ``_``). Unknown keys raise a descriptive ``ValueError`` immediately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

KNOWN_SECTIONS: tuple[str, ...] = ("preprocess", "run", "evaluate", "verify")
_SHARED_KEYS: tuple[str, ...] = ("shared", "common")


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
        if isinstance(val, Mapping):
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

    # Multi-value arguments (e.g. nargs="+")
    if action.nargs in ("+", "*"):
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

    if known.config is not None:
        raw = load_config_file(known.config)
        actions_by_dest: dict[str, argparse.Action] = {
            a.dest: a for a in parser._actions if a.dest not in ("help", "config")
        }

        # Apply matching shared keys first (non-matching shared keys are ignored so
        # one unified config can share paths like bundle_dir/cache_dir across stages)
        shared_raw = _extract_shared_config(raw)
        coerced_defaults: dict[str, Any] = {}
        for k, v in shared_raw.items():
            if k in actions_by_dest:
                coerced_defaults[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

        # Apply section-specific keys with strict validation against parser flags
        sec_raw = extract_section_config(raw, section)
        unknown_keys = sorted(k for k in sec_raw if k not in actions_by_dest)
        if unknown_keys:
            raise ValueError(
                f"Unknown config key(s) in {known.config} (section={section!r}): "
                f"{unknown_keys}. Run with `--help` to see supported options."
            )
        for k, v in sec_raw.items():
            coerced_defaults[k] = _coerce_value_for_action(k, v, actions_by_dest[k])

        parser.set_defaults(**coerced_defaults)

    args = parser.parse_args(argv)

    missing = [f for f in required_fields if getattr(args, f, None) is None]
    if missing:
        flags = ", ".join("--" + f.replace("_", "-") for f in missing)
        parser.error(
            f"the following arguments are required (via CLI or --config): {flags}"
        )
    return args


def _json_safe(obj: Any) -> Any:
    """Convert Path / numpy scalars / tuples to JSON-serializable primitives."""
    if isinstance(obj, Path):
        return str(obj)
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
