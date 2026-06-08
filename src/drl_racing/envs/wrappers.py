from __future__ import annotations

from typing import Any

import gymnasium as gym


class OffRoadPenaltyWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        min_onroad_wheels: int = 2,
        grace_steps: int = 12,
        penalty_per_step: float = 0.3,
        terminate_after_steps: int = 90,
        terminal_penalty: float = 25.0,
    ) -> None:
        super().__init__(env)

        if min_onroad_wheels < 0 or min_onroad_wheels > 4:
            raise ValueError("min_onroad_wheels must be between 0 and 4")

        self.min_onroad_wheels = min_onroad_wheels
        self.grace_steps = grace_steps
        self.penalty_per_step = penalty_per_step
        self.terminate_after_steps = terminate_after_steps
        self.terminal_penalty = terminal_penalty

        self.consecutive_offroad_steps = 0
        self.total_offroad_steps = 0
        self.max_consecutive_offroad_steps = 0
        self.total_offroad_penalty = 0.0

    def reset(self, **kwargs: Any):
        self.consecutive_offroad_steps = 0
        self.total_offroad_steps = 0
        self.max_consecutive_offroad_steps = 0
        self.total_offroad_penalty = 0.0

        return self.env.reset(**kwargs)

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)

        onroad_wheels = self._count_onroad_wheels()
        is_offroad = False

        if onroad_wheels is not None:
            is_offroad = onroad_wheels < self.min_onroad_wheels

        step_penalty = 0.0
        terminated_by_offroad = False

        if is_offroad and not terminated and not truncated:
            self.consecutive_offroad_steps += 1
            self.total_offroad_steps += 1
            self.max_consecutive_offroad_steps = max(
                self.max_consecutive_offroad_steps,
                self.consecutive_offroad_steps,
            )

            if self.consecutive_offroad_steps > self.grace_steps:
                step_penalty += self.penalty_per_step

            if self.consecutive_offroad_steps >= self.terminate_after_steps:
                step_penalty += self.terminal_penalty
                terminated = True
                terminated_by_offroad = True

        else:
            self.consecutive_offroad_steps = 0

        reward -= step_penalty
        self.total_offroad_penalty += step_penalty

        info = dict(info)
        info["onroad_wheels"] = onroad_wheels
        info["is_offroad"] = is_offroad
        info["consecutive_offroad_steps"] = self.consecutive_offroad_steps
        info["total_offroad_steps"] = self.total_offroad_steps
        info["max_consecutive_offroad_steps"] = self.max_consecutive_offroad_steps
        info["offroad_step_penalty"] = step_penalty
        info["total_offroad_penalty"] = self.total_offroad_penalty
        info["terminated_by_offroad"] = terminated_by_offroad

        return obs, reward, terminated, truncated, info

    def _count_onroad_wheels(self) -> int | None:
        car = getattr(self.unwrapped, "car", None)

        if car is None:
            return None

        wheels = getattr(car, "wheels", None)

        if wheels is None:
            return None

        onroad_wheels = 0

        for wheel in wheels:
            tiles = getattr(wheel, "tiles", None)

            if tiles:
                onroad_wheels += 1

        return onroad_wheels