from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command where a share of envs get a pure turn-in-place command.

    With independent uniform sampling of (vx, vy, wz), commands with ~zero linear velocity and a
    meaningful yaw rate are very rare, so the policy barely trains point turns. On each resample,
    a fraction ``rel_turning_envs`` of the resampled envs gets vx = vy = 0 and
    |wz| in [min_turn_ang_vel, max of ranges.ang_vel_z] with a random sign.
    """

    cfg: TurnInPlaceVelocityCommandCfg

    def __init__(self, cfg: TurnInPlaceVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_turning_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if self.cfg.rel_turning_envs <= 0.0:
            self.is_turning_env[env_ids] = False
            return

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = len(env_ids)
        turning = torch.rand(n, device=self.device) <= self.cfg.rel_turning_envs
        self.is_turning_env[env_ids] = turning
        ids = env_ids[turning]
        if len(ids) == 0:
            return

        # random direction; magnitude from min_turn_ang_vel up to the current range limit on that side
        lo, hi = self.cfg.ranges.ang_vel_z
        positive = torch.rand(len(ids), device=self.device) < 0.5
        max_mag = torch.where(positive, torch.tensor(hi, device=self.device), torch.tensor(-lo, device=self.device))
        max_mag = torch.clamp(max_mag, min=0.0)
        min_mag = torch.clamp(torch.full_like(max_mag, self.cfg.min_turn_ang_vel), max=max_mag)
        mag = min_mag + (max_mag - min_mag) * torch.rand(len(ids), device=self.device)

        self.vel_command_b[ids, 0] = 0.0
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_b[ids, 2] = torch.where(positive, mag, -mag)
        # a turning env is never also a standing env (standing would zero the yaw command)
        self.is_standing_env[ids] = False


@configclass
class TurnInPlaceVelocityCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = TurnInPlaceVelocityCommand

    rel_turning_envs: float = 0.0
    """Probability that a resampled env gets a pure turn-in-place command (vx = vy = 0)."""

    min_turn_ang_vel: float = 0.2
    """Minimum |yaw rate| (rad/s) for turn-in-place commands, so they are real turns, not noise."""
