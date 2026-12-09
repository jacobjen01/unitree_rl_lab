"""Moves the arms around in sim, standing in for the Meta Quest arm teleop.

The policy does not control the arms. This command term picks a random arm pose every few
seconds and moves the arm joint targets towards it at a limited speed, like a person moving the
arms with a headset would. The leg policy has to keep walking whatever the arms do.

How far the arms move from their default pose is set by `level` (0 = always default pose,
1 = anywhere in `ranges`). A curriculum (mdp.arm_motion_levels) raises it during training.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class ArmMotionCommand(CommandTerm):
    cfg: ArmMotionCommandCfg

    def __init__(self, cfg: ArmMotionCommandCfg, env):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.joint_ids, self.joint_names = self.robot.find_joints(cfg.joint_names, preserve_order=True)

        # per-joint range [lo, hi] the random arm poses are drawn from
        lo, hi = [], []
        for name in self.joint_names:
            match = [r for pattern, r in cfg.ranges.items() if re.fullmatch(pattern, name)]
            if len(match) != 1:
                raise ValueError(f"arm joint {name} matches {len(match)} entries of ranges (needs exactly 1)")
            lo.append(match[0][0])
            hi.append(match[0][1])
        self.range_lo = torch.tensor(lo, device=self.device)
        self.range_hi = torch.tensor(hi, device=self.device)

        self.default = self.robot.data.default_joint_pos[:, self.joint_ids].clone()
        self.goal = self.default.clone()  # the pose the arms are moving towards
        self.target = self.default.clone()  # the arm joint targets sent to the motors right now
        self.speed = torch.ones(self.num_envs, 1, device=self.device)  # rad/s, per env

    @property
    def command(self) -> torch.Tensor:
        """Current arm joint targets, shape (num_envs, num_arm_joints)."""
        return self.target

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)  # also picks a new goal
        if env_ids is None:
            env_ids = slice(None)
        # robot joints are reset to the default pose, so start the arm targets there too
        self.target[env_ids] = self.default[env_ids]
        self.robot.set_joint_position_target(self.target, joint_ids=self.joint_ids)
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        n = len(env_ids)
        # random pose inside the ranges, scaled towards the default pose by the curriculum level
        pose = self.range_lo + (self.range_hi - self.range_lo) * torch.rand(n, len(self.joint_ids), device=self.device)
        goal = self.default[env_ids] + self.cfg.level * (pose - self.default[env_ids])
        # some envs keep the arms at the default pose, so normal walking stays good
        keep_default = torch.rand(n, device=self.device) < self.cfg.rel_default_envs
        goal[keep_default] = self.default[env_ids][keep_default]
        self.goal[env_ids] = goal
        self.speed[env_ids] = torch.empty(n, 1, device=self.device).uniform_(*self.cfg.speed_range)

    def _update_command(self):
        # move the targets towards the goal, at most `speed` rad/s per joint
        max_step = self.speed * self._env.step_dt
        self.target += torch.clamp(self.goal - self.target, -max_step, max_step)
        self.robot.set_joint_position_target(self.target, joint_ids=self.joint_ids)

    def _update_metrics(self):
        pass


@configclass
class ArmMotionCommandCfg(CommandTermCfg):
    class_type: type = ArmMotionCommand

    asset_name: str = "robot"

    joint_names: list[str] = MISSING
    """Arm joints that this term moves (the policy must not control these)."""

    ranges: dict[str, tuple[float, float]] = MISSING
    """Joint-name regex -> (lo, hi) in rad. Random arm poses are drawn from these ranges."""

    level: float = 0.1
    """0 = arms always at the default pose, 1 = anywhere in `ranges`. Raised by the curriculum."""

    speed_range: tuple[float, float] = (0.5, 2.0)
    """How fast the arms move to a new pose (rad/s per joint), drawn per pose."""

    rel_default_envs: float = 0.2
    """Share of new poses that are just the default pose."""
