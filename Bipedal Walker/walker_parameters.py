"""Walker geometry and TD3 settings used by training and the calibrated simulator."""

import math
import sys

import numpy as np

ENV_ID = "BipedalWalker-v3"


def finite_number(value):
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def validate_td3_settings(td3):
    for key, minimum in (("buffer_size", 1), ("batch_size", 1), ("policy_delay", 1),
                         ("learning_starts", 0), ("gradient_steps", -1)):
        value = td3.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"td3.{key} must be an integer greater than or equal to {minimum}.")
    layers = td3["net_arch"]
    if not isinstance(layers, list) or any(type(width) is not int or width < 1 for width in layers):
        raise ValueError("net_arch must be a list of positive hidden-layer widths.")
    for key in ("learning_rate", "gamma", "tau", "action_noise_std", "target_policy_noise", "target_noise_clip"):
        if not finite_number(td3.get(key)) or td3[key] < 0:
            raise ValueError(f"td3.{key} must be a finite, nonnegative number.")
    if td3["learning_rate"] == 0 or td3["gamma"] > 1 or td3["tau"] > 1:
        raise ValueError("Use a positive learning rate and set gamma and tau in [0, 1].")


def sample_segment_lengths(rng, count, mean, variance):
    """Sample Gamma(mean**2 / variance, variance / mean) once per walker."""
    if variance == 0:
        return [float(mean)] * count
    mean, variance = float(mean), float(variance)
    shape, scale = mean * mean / variance, variance / mean
    if not (0 < shape < math.inf and 0 < scale < math.inf):
        raise ValueError("The Gamma shape and scale must be positive and finite at this precision.")
    lengths = rng.gamma(shape=shape, scale=scale, size=count)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("The Gamma sampler produced an unrepresentable leg length. Reduce gamma_seg.")
    return lengths.tolist()
