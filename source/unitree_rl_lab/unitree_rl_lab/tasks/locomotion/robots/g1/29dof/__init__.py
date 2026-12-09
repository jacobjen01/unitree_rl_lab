import gymnasium as gym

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

gym.register(
    id="Unitree-G1-29dof-Velocity-Steady",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_env_cfg:SteadyRobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_env_cfg:SteadyRobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Velocity-SteadyTurn",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_env_cfg:SteadyTurnRobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_env_cfg:SteadyTurnRobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Velocity-SteadyPivot",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_pivot_env_cfg:SteadyPivotRobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_pivot_env_cfg:SteadyPivotRobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Velocity-SteadyArms",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_arms_env_cfg:SteadyArmsRobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_arms_env_cfg:SteadyArmsRobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-G1-29dof-Velocity-SteadyPivotPhase",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steady_pivot_phase_env_cfg:SteadyPivotPhaseRobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.steady_pivot_phase_env_cfg:SteadyPivotPhaseRobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:ShortPPORunnerCfg",
    },
)
