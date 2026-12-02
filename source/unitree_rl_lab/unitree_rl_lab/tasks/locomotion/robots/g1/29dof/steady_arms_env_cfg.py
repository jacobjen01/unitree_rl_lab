"""G1 29-DoF SteadyPivot task where the policy controls only legs + waist, and the arms are moved
around by something else (in sim: a random arm motion generator; on the robot: the Meta Quest
arm teleop).

What is different from SteadyPivot:
  1. Actions: only the 12 leg joints + 3 waist joints (15 instead of 29).
  2. Arms: the `arm_motion` command moves the 14 arm joints to random poses at random speeds.
     A curriculum starts with small arm movements and makes them bigger as walking gets good.
  3. Hands: 0-0.5 kg extra mass at each hand (things the robot might hold).
  4. Rewards: no arm penalties (the policy can't control the arms), and the joint penalties only
     look at legs + waist. Arm contacts with the body don't count as "undesired contacts".

Observations are unchanged: the policy still sees all 29 joints, so it knows where the arms are.
Because actions are now 15 instead of 29, policies from the other tasks can't be resumed here,
and g1_ctrl needs changes before it can run this policy (it assumes the policy drives all 29).
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp

from .steady_pivot_env_cfg import SteadyPivotRobotEnvCfg

LEG_WAIST_JOINTS = [".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", "waist_.*"]
ARM_JOINTS = [".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_.*"]

# Where the random arm poses come from (rad). Roughly what a person does with a headset; kept
# inside the joint limits and mostly away from the body. Sign conventions: shoulder pitch
# negative = arm forward/up; left shoulder roll positive = arm out to the side (right is mirrored).
ARM_RANGES = {
    ".*_shoulder_pitch_joint": (-2.0, 1.0),
    "left_shoulder_roll_joint": (-0.1, 1.5),
    "right_shoulder_roll_joint": (-1.5, 0.1),
    ".*_shoulder_yaw_joint": (-1.0, 1.0),
    ".*_elbow_joint": (-0.5, 2.0),
    ".*_wrist_roll_joint": (-1.5, 1.5),
    ".*_wrist_pitch_joint": (-1.0, 1.0),
    ".*_wrist_yaw_joint": (-1.0, 1.0),
}


@configclass
class SteadyArmsRobotEnvCfg(SteadyPivotRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 1. the policy only drives legs + waist
        self.actions.JointPositionAction.joint_names = LEG_WAIST_JOINTS

        # 2. the arms are moved by the arm motion generator, with a curriculum on how far they move
        self.commands.arm_motion = mdp.ArmMotionCommandCfg(
            joint_names=ARM_JOINTS,
            ranges=ARM_RANGES,
            level=0.1,  # start with small movements around the default pose
            speed_range=(0.5, 2.0),  # rad/s
            rel_default_envs=0.2,
            resampling_time_range=(1.0, 4.0),  # a new arm pose every 1-4 s
        )
        self.curriculum.arm_motion_levels = CurrTerm(func=mdp.arm_motion_levels)

        # 3. something in the hands
        self.events.add_hand_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_wrist_yaw_link"),
                "mass_distribution_params": (0.0, 0.5),
                "operation": "add",
            },
        )

        # 4. rewards: nothing about the arms
        self.rewards.joint_deviation_arms = None
        for name in ["joint_vel", "joint_acc", "dof_pos_limits", "energy"]:
            # (each term needs its own SceneEntityCfg; Isaac Lab fills it in per term)
            getattr(self.rewards, name).params["asset_cfg"] = SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS)
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["(?!.*(ankle|shoulder|elbow|wrist|hand)).*"]
        )


@configclass
class SteadyArmsRobotPlayEnvCfg(SteadyArmsRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 10
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.arm_motion.level = 1.0  # full arm movement when playing
