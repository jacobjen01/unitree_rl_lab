"""G1 29-DoF SteadyTurn task with explicit turn-in-place (pivot) commands.

The SteadyTurn policy is poor at point turns. With independent uniform sampling of
(vx in [-0.5, 1.0], vy in [-0.3, 0.3], wz in [-0.5, 0.5]), only ~4% of commands have both
|vx| and |vy| < 0.1 m/s, and only ~half of those ask for a meaningful turn, so ~2% of training
is real point turning. The 2% standing envs zero the yaw command too, so they do not help.

Here a share of resampled envs gets a pure turn command (vx = vy = 0, |wz| >= 0.2 rad/s).
The hip yaw deviation penalty is also weakened (turning in place needs hip yaw), and a few more
envs stand still. Observations and actions are unchanged from SteadyTurn, so policies run in the
same deploy/sim2sim scripts.
"""

import dataclasses

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .steady_env_cfg import SteadyTurnRobotEnvCfg


@configclass
class SteadyPivotRobotEnvCfg(SteadyTurnRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # swap the velocity command for the pivot variant, keeping every other setting as-is
        old = self.commands.base_velocity
        fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "class_type"}
        self.commands.base_velocity = mdp.PivotVelocityCommandCfg(
            **fields,
            rel_turning_envs=0.1,  # ~12% of commands are pure turns incl. natural ones (vs ~2% before)
            min_turn_ang_vel=0.2,  # rad/s; up to the +-0.5 rad/s range limit
        )

        # a bit more standing (base: 0.02) so stopping stays solid when switching between turning and standing
        self.commands.base_velocity.rel_standing_envs = 0.05

        # Tigthen reward so standing still doesn't get rewarded as much when it should be turning
        self.rewards.track_ang_vel_z.params["std"] = 0.25

        # turning in place needs hip yaw. joint_deviation_legs penalized hip roll and hip yaw at -1.0;
        # keep hip roll there and move hip yaw to its own, much weaker term.
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_roll_joint"]
        )
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.25,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])},
        )


@configclass
class SteadyPivotRobotPlayEnvCfg(SteadyPivotRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
