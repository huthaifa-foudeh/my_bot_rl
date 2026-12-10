"""v3 stack: stereo depth + 1-D circular polar CNN + residual Pre-LN MLP (see docs/STEREO_MLP_SPEC.md)."""

from .encoders import depth_to_z_tilde_u8
from .networks import MEM_DIM, ActorV3, TwinCriticV3
from .stereo import StereoDepthEstimator

__all__ = ["ActorV3", "TwinCriticV3", "StereoDepthEstimator", "depth_to_z_tilde_u8", "MEM_DIM"]
