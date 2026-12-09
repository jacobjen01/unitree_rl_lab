import gymnasium as gym

# stock unitree_rl_lab task
gym.register(
    id="Unitree-G1-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# steady walking, turning in place and standing still (all 29 joints)
gym.register(
    id="Unitree-G1-29dof-Locomotion",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:LocomotionEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:LocomotionPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)

# WIP: Locomotion with the policy driving only legs + waist; arms moved externally (teleop)
gym.register(
    id="Unitree-G1-29dof-Locomotion-LegsOnly",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_legs_only_env_cfg:LocomotionLegsOnlyEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.locomotion_legs_only_env_cfg:LocomotionLegsOnlyPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)
