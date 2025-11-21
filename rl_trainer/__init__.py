"""
RL-Trainer: Universal Reinforcement Learning Training Framework

Supports 11 algorithms from Stable-Baselines3 and SB3-Contrib:
- DQN, A2C, PPO, SAC, TD3, DDPG (SB3)
- QR-DQN, TQC, TRPO, ARS, RecurrentPPO (SB3-Contrib)
"""

from .trainer import (
    train_rl_agent,
    train_dqn,
    train_ppo,
    train_sac,
    train_td3,
    SUPPORTED_ALGORITHMS,
    load_config,
    get_algorithm_class,
)

from .utils import (
    create_env,
    load_model,
    evaluate_agent,
    save_config,
    load_hyperparameters,
    get_action_space_type,
    get_recommended_algorithms,
    print_env_info,
    linear_schedule,
    exponential_schedule,
)

from .callbacks import (
    ProgressCallback,
    SaveBestModelCallback,
    TensorBoardCallback,
    StopTrainingOnRewardThreshold,
    LearningRateScheduleCallback,
    MetricsCallback,
)

__version__ = '1.0.0'
__author__ = 'RL-Train Package'

__all__ = [
    # Main training function
    'train_rl_agent',
    'train_dqn',
    'train_ppo',
    'train_sac',
    'train_td3',

    # Core utilities
    'SUPPORTED_ALGORITHMS',
    'load_config',
    'get_algorithm_class',

    # Environment utilities
    'create_env',
    'load_model',
    'evaluate_agent',
    'save_config',
    'load_hyperparameters',
    'get_action_space_type',
    'get_recommended_algorithms',
    'print_env_info',

    # Schedules
    'linear_schedule',
    'exponential_schedule',

    # Callbacks
    'ProgressCallback',
    'SaveBestModelCallback',
    'TensorBoardCallback',
    'StopTrainingOnRewardThreshold',
    'LearningRateScheduleCallback',
    'MetricsCallback',
]
