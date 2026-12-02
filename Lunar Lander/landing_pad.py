"""Adjust the centered landing pad in Gymnasium's LunarLander-v3."""

from itertools import pairwise
from numbers import Real

import gymnasium as gym
import numpy as np
from gymnasium.utils import RecordConstructorArgs


def validate_inter_flag_distance(percent):
    if isinstance(percent, bool) or not isinstance(percent, Real) or not 0 <= percent <= 100:
        raise ValueError("INTER_FLAG_DISTANCE must be a number from 0 to 100 (percent of screen width).")
    return float(percent) if percent else 0.0


class AdjustableLandingPad(gym.Wrapper, RecordConstructorArgs):
    """Resize the physical landing surface and its flagpoles on each reset."""

    def __init__(self, env, percent):
        self.percent = validate_inter_flag_distance(percent)
        RecordConstructorArgs.__init__(self, percent=self.percent)
        gym.Wrapper.__init__(self, env)

    def reset(self, *, seed=None, options=None):
        # A model-based simulation only samples widths and never resets a Box2D world.
        from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_H, VIEWPORT_W

        observation, info = self.env.reset(seed=seed, options=options)
        lander = self.unwrapped
        world_width = VIEWPORT_W / SCALE
        half_gap = world_width * self.percent / 200
        left, right = world_width / 2 - half_gap, world_width / 2 + half_gap

        # At the stock width, keep Gymnasium's original fixtures and seeded trajectory.
        if (left, right) == (lander.helipad_x1, lander.helipad_x2):
            return observation, info

        # The lower edge of each sky polygon is also a Box2D terrain edge.
        vertices = [polygon[0] for polygon in lander.sky_polys] + [lander.sky_polys[-1][1]]
        original_x, heights = zip(*vertices)
        # Stretch the pad and its two flanks horizontally, keeping each seeded height.
        new_x = np.interp(
            original_x,
            [0, lander.helipad_x1, lander.helipad_x2, world_width],
            [0, left, right, world_width],
        )
        # Use Box2D's coordinate precision for both collision and rendering.
        profile = zip(new_x.astype(np.float32).tolist(), heights, strict=True)

        moon = lander.moon
        for fixture in list(moon.fixtures):
            moon.DestroyFixture(fixture)
        moon.CreateEdgeFixture(vertices=[(0, 0), (world_width, 0)])
        lander.sky_polys = []
        sky_height = VIEWPORT_H / SCALE
        for start, end in pairwise(profile):
            if start[0] == end[0]:
                continue  # At the endpoints of the percentage range, some edges collapse.
            moon.CreateEdgeFixture(vertices=[start, end], density=0, friction=0.1)
            lander.sky_polys.append([start, end, (end[0], sky_height), (start[0], sky_height)])
        lander.helipad_x1, lander.helipad_x2 = left, right

        return observation, info
