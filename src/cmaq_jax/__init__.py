"""CMAQ-JAX: Differentiable 3D GPU-native JAX port of EPA CMAQ v6.0 (CB6r5, CRACMM2, CRACMM3)."""

from jax import config as _jax_config

# Stiff atmospheric chemistry requires 64-bit floating-point precision.
_jax_config.update("jax_enable_x64", True)

__version__ = "1.0.0"
