"""G1 29-DoF locomotion: steady walking that follows velocity commands, turns in place and stands still.

Built on unitree_rl_lab's velocity task (velocity_env_cfg.RobotEnvCfg). Same robot and actions;
the policy additionally observes a gait clock. Each change below says what it fixed. The history
behind them (Steady -> SteadyTurn -> SteadyPivot -> SteadyPivotPhase, Nov-Dec 2026) in short:

- The stock task tracked velocity loosely and twisted its torso while walking. Tighter linear
  tracking and a heavier roll/pitch penalty fixed that.
- It never trained turning faster than +-0.1 rad/s: its yaw range starts there with no
  curriculum, and enabling the yaw curriculum did not help (it never grew). Training the full
  +-0.5 rad/s range from the start works.
- It could not turn in place. With uniform command sampling only ~2% of commands are pure turns,
  turning in place needs hip yaw (penalized at -1.0), and above all the `gait` reward scores
  stance/swing against a clock the policy could not see. So nothing rewarded stepping, and pure
  turns became a shuffle. Fixed with explicit turn-in-place commands, a weak hip yaw penalty and
  the gait clock (gait_phase) as an observation.
- With the clock alone, the policy chased the gait reward, turned less and never stopped stepping.
  Fixed by weighing yaw tracking above gait and rewarding both feet on the ground at zero command.

Deploy: the policy obs is 98 dims per frame x 5 history = 490 (gait_phase last). g1_ctrl supports
gait_phase and reads the obs list from params/deploy.yaml; sim2sim/g1_29dof_policy_ros2.py detects
it from deploy.yaml too.
"""

import dataclasses
import math

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .velocity_env_cfg import RobotEnvCfg

# gait clock period (s); must match the gait reward's period (velocity_env_cfg.RewardsCfg.gait)
GAIT_PERIOD = 0.8


@configclass
class LocomotionEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ---- commands
        # full yaw range from the start (base: starts at +-0.1 and never grows)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.commands.base_velocity.limit_ranges.ang_vel_z = (-0.5, 0.5)
        # turn-in-place commands: 10% of resampled envs get vx = vy = 0 and 0.2 <= |wz| <= 0.5 rad/s
        # (uniform sampling alone gives ~2%). The rest of the command settings are kept as-is.
        old = self.commands.base_velocity
        fields = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "class_type"}
        self.commands.base_velocity = mdp.TurnInPlaceVelocityCommandCfg(
            **fields, rel_turning_envs=0.1, min_turn_ang_vel=0.2
        )
        # standing still trained often enough to stop cleanly (base: 0.02)
        self.commands.base_velocity.rel_standing_envs = 0.15

        # ---- observations: the gait clock (sin/cos), appended as the last term of each group
        assert self.rewards.gait.params["period"] == GAIT_PERIOD
        self.observations.policy.gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": GAIT_PERIOD})
        self.observations.critic.gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": GAIT_PERIOD})

        # ---- rewards
        # tighter linear tracking (base std 0.5): with 0.5 a 0.28 m/s error still earns ~73%
        self.rewards.track_lin_vel_xy.params["std"] = math.sqrt(0.0625)  # = 0.25
        # yaw tracking weighs more than the gait reward (base: 0.5; std stays 0.5, as 0.25 gave too
        # little reward when far off)
        self.rewards.track_ang_vel_z.weight = 1.5
        # stepping in rhythm pays, but can't dominate command tracking (base: 0.5)
        self.rewards.gait.weight = 0.3
        # stand still: both feet on the ground when the command norm is < 0.1 (where gait switches off)
        self.rewards.stand_still_contact = RewTerm(
            func=mdp.feet_contact_without_cmd,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            },
        )
        # less torso roll/pitch rocking (base: -0.05)
        self.rewards.base_angular_velocity.weight = -0.1
        # turning in place needs hip yaw: keep hip roll at -1.0, give hip yaw its own weak penalty
        self.rewards.joint_deviation_legs.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_roll_joint"]
        )
        self.rewards.joint_deviation_hip_yaw = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.25,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_yaw_joint"])},
        )


@configclass
class LocomotionPlayEnvCfg(LocomotionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
