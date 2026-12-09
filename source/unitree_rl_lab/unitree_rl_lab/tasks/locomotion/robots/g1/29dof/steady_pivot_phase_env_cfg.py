"""G1 29-DoF SteadyPivot task with the gait clock (gait_phase) as an observation.

SteadyPivot policies still barely turn in place: on a pure 0.35 rad/s turn they reach ~40-50% of
the command, while turning fine as soon as there is a little forward speed. Measured per-term
rewards showed why: the `gait` reward (period 0.8 s, weight 0.5) scores stance/swing against an
episode clock, but the clock was not observed (gait_phase is commented out in
velocity_env_cfg.py). The policy can't sync to it, so walking scores ~0.52 and standing with both
feet down scores ~0.55: nothing rewards stepping, and pure turns end up as a shuffle.

With gait_phase (sin/cos of the same 0.8 s clock) observed, the gait reward pays fully for
stepping in rhythm whenever the command is non-zero (yaw included), so a pure turn becomes
stepping in place plus hip yaw.

Rewards are rebalanced on top of SteadyPivot (see __post_init__): with the clock alone the policy
chased the gait reward, turned less, and never stopped stepping.

Deploy: the policy obs gains 2 dims per frame (98 x 5 history = 490). g1_ctrl supports gait_phase
and reads the obs list from params/deploy.yaml. sim2sim/g1_29dof_policy_ros2.py detects it from
deploy.yaml. Policies from earlier tasks can't be fine-tuned into this one (different obs size).
"""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .steady_pivot_env_cfg import SteadyPivotRobotEnvCfg

# must match the gait reward's period (velocity_env_cfg.RewardsCfg.gait)
GAIT_PERIOD = 0.8


@configclass
class SteadyPivotPhaseRobotEnvCfg(SteadyPivotRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        assert self.rewards.gait.params["period"] == GAIT_PERIOD
        # appended as the last obs term of each group
        self.observations.policy.gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": GAIT_PERIOD})
        self.observations.critic.gait_phase = ObsTerm(func=mdp.gait_phase, params={"period": GAIT_PERIOD})

        # -- reward balance. The first run (2026-12-02_14-13-56) chased the gait reward (0.50 -> 0.91)
        #    while yaw tracking fell (0.25 -> 0.19), and it stepped at the clock rate (2.34 steps/s)
        #    even with a zero command: nothing paid for standing still.
        # yaw tracking: back to std 0.5 (0.25 gave too little reward when far off) and heavier than gait
        self.rewards.track_ang_vel_z.params["std"] = 0.5
        self.rewards.track_ang_vel_z.weight = 1.5
        # stepping in rhythm still pays, but can't dominate the command tracking
        self.rewards.gait.weight = 0.3
        # stand still: reward both feet on the ground when the command norm is < 0.1 (where the gait
        # reward switches off), and train standing more often (SteadyPivot: 0.05)
        self.rewards.stand_still_contact = RewTerm(
            func=mdp.feet_contact_without_cmd,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            },
        )
        self.commands.base_velocity.rel_standing_envs = 0.15


@configclass
class SteadyPivotPhaseRobotPlayEnvCfg(SteadyPivotPhaseRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
