"""Stiff ODE solvers for chemical kinetics in JAX."""

from .ros3 import ROS3Config, ros3_integrate

__all__ = ["ROS3Config", "ros3_integrate"]
