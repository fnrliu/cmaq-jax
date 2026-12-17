"""Named profiler scopes for CMAQ-JAX operators.

``op_scope("chem")`` wraps an operator entry point in ``jax.named_scope("cmaq_chem")``. Named scopes only
annotate the lowered operations' metadata, so compiled numerics are unchanged; they let a
``jax.profiler`` trace (``advanced.profile_dir``) attribute GPU time to model operators.
Nested operators (e.g. gravitational settling inside vertical diffusion) are attributed to the
innermost scope by ``tools/profiling/operator_breakdown.py``.
"""

from __future__ import annotations

import functools
from typing import Callable, TypeVar

import jax

F = TypeVar("F", bound=Callable)

SCOPE_PREFIX = "cmaq_"


def op_scope(name: str) -> Callable[[F], F]:
    """Decorate an operator so everything it traces is grouped under ``cmaq_<name>``."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            with jax.named_scope(f"{SCOPE_PREFIX}{name}"):
                return fn(*args, **kwargs)

        return wrapped  # type: ignore[return-value]

    return deco
