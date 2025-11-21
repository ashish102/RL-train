"""
Utility functions for RL training.
"""

import gymnasium as gym
import numpy as np
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Union, Callable

from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed


def create_env(
    env_id: str,
    n_envs: int = 1,
    seed: Optional[int] = None,
    monitor_dir: Optional[str] = None,
    wrapper_class: Optional[Callable] = None,
    vec_env_cls: str = 'dummy',
    norm_obs: bool = False,
    norm_reward: bool = False,
    **env_kwargs,
) -> gym.Env:
    """
    Create and configure a vectorized environment.

    Args:
        env_id: Gymnasium environment ID
        n_envs: Number of parallel environments
        seed: Random seed
        monitor_dir: Directory to save monitor logs
        wrapper_class: Optional wrapper to apply to each env
        vec_env_cls: 'dummy' or 'subproc'
        norm_obs: Normalize observations
        norm_reward: Normalize rewards
        **env_kwargs: Additional kwargs for gym.make

    Returns:
        Vectorized environment
    """
    def make_env(rank: int) -> Callable:
        def _init() -> gym.Env:
            env = gym.make(env_id, **env_kwargs)

            # Apply custom wrapper
            if wrapper_class is not None:
                env = wrapper_class(env)

            # Monitor wrapper
            if monitor_dir is not None:
                monitor_path = Path(monitor_dir) / f"env_{rank}"
                monitor_path.mkdir(parents=True, exist_ok=True)
                env = Monitor(env, str(monitor_path))
            else:
                env = Monitor(env)

            # Set seed
            if seed is not None:
                env.reset(seed=seed + rank)
                env.action_space.seed(seed + rank)

            return env
        return _init

    # Set global seed
    if seed is not None:
        set_random_seed(seed)

    # Create vectorized environment
    if n_envs == 1 or vec_env_cls == 'dummy':
        env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    else:
        env = SubprocVecEnv([make_env(i) for i in range(n_envs)])

    # Normalize if requested
    if norm_obs or norm_reward:
        env = VecNormalize(env, norm_obs=norm_obs, norm_reward=norm_reward)

    return env


def load_model(
    model_path: str,
    env: Optional[gym.Env] = None,
    algorithm: Optional[str] = None,
    custom_objects: Optional[Dict] = None,
):
    """
    Load a trained model from disk.

    Args:
        model_path: Path to saved model
        env: Environment (optional, for continuing training)
        algorithm: Algorithm name (if not inferrable from path)
        custom_objects: Custom objects for loading

    Returns:
        Loaded model
    """
    from stable_baselines3 import DQN, A2C, PPO, SAC, TD3, DDPG

    algo_map = {
        'dqn': DQN,
        'a2c': A2C,
        'ppo': PPO,
        'sac': SAC,
        'td3': TD3,
        'ddpg': DDPG,
    }

    try:
        from sb3_contrib import QRDQN, TQC, TRPO, ARS, RecurrentPPO
        algo_map.update({
            'qrdqn': QRDQN,
            'qr-dqn': QRDQN,
            'tqc': TQC,
            'trpo': TRPO,
            'ars': ARS,
            'recurrentppo': RecurrentPPO,
        })
    except ImportError:
        pass

    # Infer algorithm from path if not provided
    if algorithm is None:
        path_lower = str(model_path).lower()
        for algo_name in algo_map.keys():
            if algo_name in path_lower:
                algorithm = algo_name
                break

    if algorithm is None:
        raise ValueError(
            "Could not infer algorithm from path. Please provide 'algorithm' argument."
        )

    algo_class = algo_map[algorithm.lower()]
    return algo_class.load(model_path, env=env, custom_objects=custom_objects)


def evaluate_agent(
    model,
    env: gym.Env,
    n_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    return_episode_rewards: bool = False,
) -> Union[tuple, Dict[str, Any]]:
    """
    Evaluate a trained agent.

    Args:
        model: Trained model
        env: Evaluation environment
        n_episodes: Number of evaluation episodes
        deterministic: Use deterministic actions
        render: Render environment
        return_episode_rewards: Return full episode rewards list

    Returns:
        Evaluation statistics
    """
    from stable_baselines3.common.evaluation import evaluate_policy

    episode_rewards, episode_lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=n_episodes,
        deterministic=deterministic,
        render=render,
        return_episode_rewards=True,
    )

    stats = {
        'mean_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'min_reward': float(np.min(episode_rewards)),
        'max_reward': float(np.max(episode_rewards)),
        'mean_length': float(np.mean(episode_lengths)),
        'std_length': float(np.std(episode_lengths)),
        'n_episodes': n_episodes,
    }

    if return_episode_rewards:
        stats['episode_rewards'] = episode_rewards
        stats['episode_lengths'] = episode_lengths

    return stats


def save_config(config: Dict[str, Any], path: str):
    """Save configuration to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def load_hyperparameters(config_path: str, preset: Optional[str] = None) -> Dict[str, Any]:
    """
    Load hyperparameters from YAML config with optional preset.

    Args:
        config_path: Path to YAML config
        preset: Preset name to apply (e.g., 'fast', 'balanced', 'best')

    Returns:
        Hyperparameters dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if preset and 'presets' in config:
        if preset in config['presets']:
            preset_config = config['presets'][preset]
            config = deep_merge(config, preset_config)

    return config


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_action_space_type(env: gym.Env) -> str:
    """Get action space type string."""
    from gymnasium import spaces

    if hasattr(env, 'action_space'):
        action_space = env.action_space
    else:
        raise ValueError("Environment has no action_space")

    if isinstance(action_space, spaces.Discrete):
        return 'discrete'
    elif isinstance(action_space, spaces.MultiDiscrete):
        return 'multi_discrete'
    elif isinstance(action_space, spaces.Box):
        return 'continuous'
    elif isinstance(action_space, spaces.MultiBinary):
        return 'multi_binary'
    else:
        return 'unknown'


def get_recommended_algorithms(env: gym.Env) -> List[str]:
    """Get list of recommended algorithms for an environment."""
    space_type = get_action_space_type(env)

    if space_type == 'discrete':
        return ['DQN', 'PPO', 'A2C', 'QR-DQN', 'TRPO']
    elif space_type == 'continuous':
        return ['SAC', 'TD3', 'PPO', 'TQC', 'DDPG', 'TRPO', 'ARS']
    else:
        return ['PPO', 'A2C']


def print_env_info(env: gym.Env):
    """Print environment information."""
    print("\n" + "=" * 50)
    print("Environment Information")
    print("=" * 50)

    if hasattr(env, 'spec') and env.spec is not None:
        print(f"ID: {env.spec.id}")

    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Action space type: {get_action_space_type(env)}")

    # Get recommended algorithms
    algos = get_recommended_algorithms(env)
    print(f"Recommended algorithms: {', '.join(algos)}")
    print("=" * 50 + "\n")


def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    Args:
        initial_value: Initial learning rate

    Returns:
        Schedule function
    """
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def exponential_schedule(
    initial_value: float,
    decay_rate: float = 0.99
) -> Callable[[float], float]:
    """
    Exponential learning rate schedule.

    Args:
        initial_value: Initial learning rate
        decay_rate: Decay rate per step

    Returns:
        Schedule function
    """
    def func(progress_remaining: float) -> float:
        return initial_value * (decay_rate ** (1 - progress_remaining))
    return func


def get_latest_run_id(log_dir: str) -> int:
    """Get the latest run ID from log directory."""
    log_path = Path(log_dir)
    if not log_path.exists():
        return 0

    existing = [int(p.name.split('_')[-1]) for p in log_path.iterdir()
                if p.is_dir() and p.name.split('_')[-1].isdigit()]

    return max(existing) + 1 if existing else 0


def save_training_stats(stats: Dict[str, Any], path: str):
    """Save training statistics to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)


def compare_configs(config1_path: str, config2_path: str) -> Dict[str, Any]:
    """Compare two configuration files and return differences."""
    with open(config1_path, 'r') as f:
        config1 = yaml.safe_load(f)
    with open(config2_path, 'r') as f:
        config2 = yaml.safe_load(f)

    def find_diffs(d1, d2, path=""):
        diffs = {}
        all_keys = set(d1.keys()) | set(d2.keys())

        for key in all_keys:
            current_path = f"{path}.{key}" if path else key

            if key not in d1:
                diffs[current_path] = {'config1': None, 'config2': d2[key]}
            elif key not in d2:
                diffs[current_path] = {'config1': d1[key], 'config2': None}
            elif isinstance(d1[key], dict) and isinstance(d2[key], dict):
                nested_diffs = find_diffs(d1[key], d2[key], current_path)
                diffs.update(nested_diffs)
            elif d1[key] != d2[key]:
                diffs[current_path] = {'config1': d1[key], 'config2': d2[key]}

        return diffs

    return find_diffs(config1, config2)
