"""
Universal RL Training Function for Stable-Baselines3 and SB3-Contrib

Supports 11 reinforcement learning algorithms:
- Stable-Baselines3: DQN, A2C, PPO, SAC, TD3, DDPG
- SB3-Contrib: QR-DQN, TQC, TRPO, ARS, RecurrentPPO

Author: RL-Train Package
License: MIT
"""

import gymnasium as gym
import yaml
import time
import torch
import numpy as np
from typing import Dict, Any, Tuple, Optional, Union, Type
from pathlib import Path

# SB3 imports
from stable_baselines3 import DQN, A2C, PPO, SAC, TD3, DDPG
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    StopTrainingOnNoModelImprovement,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecNormalize,
    VecMonitor,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import (
    NormalActionNoise,
    OrnsteinUhlenbeckActionNoise,
)
from stable_baselines3.common.utils import set_random_seed

# SB3-Contrib imports
try:
    from sb3_contrib import QRDQN, TQC, TRPO, ARS, RecurrentPPO
    SB3_CONTRIB_AVAILABLE = True
except ImportError:
    SB3_CONTRIB_AVAILABLE = False
    QRDQN = TQC = TRPO = ARS = RecurrentPPO = None

# Algorithm registry
SUPPORTED_ALGORITHMS: Dict[str, Type[BaseAlgorithm]] = {
    'DQN': DQN,
    'A2C': A2C,
    'PPO': PPO,
    'SAC': SAC,
    'TD3': TD3,
    'DDPG': DDPG,
}

if SB3_CONTRIB_AVAILABLE:
    SUPPORTED_ALGORITHMS.update({
        'QR-DQN': QRDQN,
        'QRDQN': QRDQN,
        'TQC': TQC,
        'TRPO': TRPO,
        'ARS': ARS,
        'RECURRENTPPO': RecurrentPPO,
        'RecurrentPPO': RecurrentPPO,
    })

# Action space compatibility
DISCRETE_ONLY = {'DQN', 'QR-DQN', 'QRDQN'}
CONTINUOUS_ONLY = {'SAC', 'TD3', 'DDPG', 'TQC', 'ARS'}
BOTH_ACTION_SPACES = {'A2C', 'PPO', 'TRPO', 'RecurrentPPO', 'RECURRENTPPO'}


def train_rl_agent(
    env: Union[gym.Env, str],
    algorithm: str,
    config_path: str,
    save_path: Optional[str] = None,
    tensorboard_log: Optional[str] = None,
    eval_env: Optional[Union[gym.Env, str]] = None,
    eval_freq: int = 10000,
    n_eval_episodes: int = 5,
    verbose: int = 1,
    seed: Optional[int] = None,
    n_envs: int = 1,
    vec_env_cls: Optional[str] = None,
) -> Tuple[BaseAlgorithm, Dict[str, Any]]:
    """
    Train an RL agent with specified algorithm and configuration.

    Args:
        env: Gymnasium environment (or environment ID string)
        algorithm: Algorithm name (case-insensitive)
                  Options: 'DQN', 'A2C', 'PPO', 'SAC', 'TD3', 'DDPG',
                          'QR-DQN', 'TQC', 'TRPO', 'ARS', 'RecurrentPPO'
        config_path: Path to YAML configuration file
        save_path: Path to save trained model (optional)
        tensorboard_log: Path for TensorBoard logs (optional)
        eval_env: Separate environment for evaluation (optional)
        eval_freq: Evaluate agent every eval_freq steps
        n_eval_episodes: Number of episodes for evaluation
        verbose: Verbosity level (0: none, 1: info, 2: debug)
        seed: Random seed for reproducibility
        n_envs: Number of parallel environments
        vec_env_cls: Vectorized environment class ('dummy' or 'subproc')

    Returns:
        model: Trained RL agent
        training_stats: Dictionary with training statistics
    """
    start_time = time.time()

    # Load configuration
    config = load_config(config_path)

    # Normalize algorithm name
    algo_name = normalize_algorithm_name(algorithm)

    # Get algorithm class
    algo_class = get_algorithm_class(algo_name)

    # Create environment string for gym.make if needed
    if isinstance(env, str):
        env_id = env
        env = make_env(env_id, n_envs, seed, vec_env_cls)
    else:
        env_id = None
        env = prepare_environment(env, config, seed, n_envs, vec_env_cls)

    # Validate action space compatibility
    validate_action_space(algo_name, env)

    # Prepare evaluation environment
    if eval_env is not None:
        if isinstance(eval_env, str):
            eval_env = make_env(eval_env, 1, seed)
        else:
            eval_env = prepare_environment(eval_env, config, seed, 1)
    elif env_id is not None:
        eval_env = make_env(env_id, 1, seed)

    # Create save directory
    if save_path:
        Path(save_path).mkdir(parents=True, exist_ok=True)

    # Create callbacks
    callbacks = create_callbacks(
        config, save_path, eval_env, eval_freq, n_eval_episodes, algo_name
    )

    # Extract hyperparameters for specific algorithm
    model_kwargs = extract_hyperparameters(config, algo_name, env)

    # Add common arguments
    if seed is not None:
        model_kwargs['seed'] = seed
    if tensorboard_log:
        model_kwargs['tensorboard_log'] = tensorboard_log
    model_kwargs['verbose'] = verbose
    model_kwargs['device'] = config.get('advanced', {}).get('device', 'auto')

    # Create model
    if verbose >= 1:
        print(f"\n{'='*60}")
        print(f"Training {algo_name} agent")
        print(f"{'='*60}")
        print(f"Config: {config_path}")
        print(f"Total timesteps: {config['training']['total_timesteps']:,}")
        if tensorboard_log:
            print(f"TensorBoard: {tensorboard_log}")
        print(f"{'='*60}\n")

    model = algo_class(env=env, **model_kwargs)

    # Train
    total_timesteps = config['training']['total_timesteps']
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    training_time = time.time() - start_time

    # Save final model
    if save_path:
        final_path = Path(save_path) / f"{algo_name.lower()}_final"
        model.save(str(final_path))
        if verbose >= 1:
            print(f"\nModel saved to: {final_path}")

        # Save normalization stats if using VecNormalize
        if isinstance(env, VecNormalize):
            norm_path = Path(save_path) / f"{algo_name.lower()}_vecnormalize.pkl"
            env.save(str(norm_path))

    # Evaluate final model
    training_stats = {
        'algorithm': algo_name,
        'total_timesteps': total_timesteps,
        'training_time_seconds': training_time,
        'training_time_formatted': format_time(training_time),
    }

    if eval_env is not None:
        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
        )
        training_stats['mean_reward'] = float(mean_reward)
        training_stats['std_reward'] = float(std_reward)

        if verbose >= 1:
            print(f"\n{'='*60}")
            print(f"Final Evaluation ({n_eval_episodes} episodes)")
            print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
            print(f"Training time: {format_time(training_time)}")
            print(f"{'='*60}\n")

    return model, training_stats


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, 'r') as f:
        config = yaml.safe_load(f)

    # Apply preset if specified
    if 'preset' in config and 'presets' in config:
        preset_name = config['preset']
        if preset_name in config['presets']:
            preset = config['presets'][preset_name]
            config = deep_merge(config, preset)

    return config


def normalize_algorithm_name(algorithm: str) -> str:
    """Normalize algorithm name to standard format."""
    name_map = {
        'dqn': 'DQN',
        'a2c': 'A2C',
        'ppo': 'PPO',
        'sac': 'SAC',
        'td3': 'TD3',
        'ddpg': 'DDPG',
        'qr-dqn': 'QR-DQN',
        'qrdqn': 'QR-DQN',
        'tqc': 'TQC',
        'trpo': 'TRPO',
        'ars': 'ARS',
        'recurrentppo': 'RecurrentPPO',
        'recurrent_ppo': 'RecurrentPPO',
        'lstm_ppo': 'RecurrentPPO',
    }
    return name_map.get(algorithm.lower(), algorithm.upper())


def get_algorithm_class(algorithm: str) -> Type[BaseAlgorithm]:
    """Get algorithm class from name."""
    if algorithm not in SUPPORTED_ALGORITHMS:
        available = ', '.join(sorted(set(
            k for k in SUPPORTED_ALGORITHMS.keys()
            if not k.isupper() or k == k.upper()
        )))
        raise ValueError(
            f"Algorithm '{algorithm}' not supported. "
            f"Available: {available}"
        )

    algo_class = SUPPORTED_ALGORITHMS[algorithm]

    if algo_class is None:
        raise ImportError(
            f"Algorithm '{algorithm}' requires sb3-contrib. "
            f"Install with: pip install sb3-contrib"
        )

    return algo_class


def validate_action_space(algorithm: str, env):
    """Validate that algorithm is compatible with environment's action space."""
    from gymnasium import spaces

    # Get action space from vectorized env
    if hasattr(env, 'action_space'):
        action_space = env.action_space
    else:
        raise ValueError("Environment must have an action_space attribute")

    is_discrete = isinstance(action_space, (spaces.Discrete, spaces.MultiDiscrete))
    is_continuous = isinstance(action_space, spaces.Box)

    if algorithm in DISCRETE_ONLY and not is_discrete:
        raise ValueError(
            f"{algorithm} only supports discrete action spaces. "
            f"Got: {type(action_space).__name__}"
        )

    if algorithm in CONTINUOUS_ONLY and not is_continuous:
        raise ValueError(
            f"{algorithm} only supports continuous action spaces. "
            f"Got: {type(action_space).__name__}"
        )


def make_env(
    env_id: str,
    n_envs: int = 1,
    seed: Optional[int] = None,
    vec_env_cls: Optional[str] = None,
) -> gym.Env:
    """Create and vectorize environment from ID."""
    def _make_env(rank: int):
        def _init():
            env = gym.make(env_id)
            env = Monitor(env)
            if seed is not None:
                env.reset(seed=seed + rank)
            return env
        return _init

    if n_envs == 1:
        env = DummyVecEnv([_make_env(0)])
    else:
        if vec_env_cls == 'subproc':
            env = SubprocVecEnv([_make_env(i) for i in range(n_envs)])
        else:
            env = DummyVecEnv([_make_env(i) for i in range(n_envs)])

    return env


def prepare_environment(
    env: gym.Env,
    config: Dict,
    seed: Optional[int],
    n_envs: int = 1,
    vec_env_cls: Optional[str] = None,
) -> gym.Env:
    """Prepare environment with monitoring and normalization."""
    # Wrap with Monitor if not already
    if not isinstance(env, Monitor):
        env = Monitor(env)

    # Set seed
    if seed is not None:
        env.reset(seed=seed)
        set_random_seed(seed)

    # Vectorize if not already
    if not hasattr(env, 'num_envs'):
        if n_envs == 1:
            env = DummyVecEnv([lambda: env])
        else:
            # For multiple envs, need to create copies
            env = DummyVecEnv([lambda: env])

    # Normalize observations/rewards if specified
    if config.get('advanced', {}).get('normalize_observations', False):
        norm_obs = config.get('advanced', {}).get('norm_obs', True)
        norm_reward = config.get('advanced', {}).get('norm_reward', True)
        env = VecNormalize(env, norm_obs=norm_obs, norm_reward=norm_reward)

    return env


def create_callbacks(
    config: Dict,
    save_path: Optional[str],
    eval_env: Optional[gym.Env],
    eval_freq: int,
    n_eval_episodes: int,
    algorithm: str,
) -> CallbackList:
    """Create training callbacks."""
    callbacks = []

    # Checkpoint callback
    callback_config = config.get('callbacks', {})
    checkpoint_config = callback_config.get('checkpoint', {})

    if checkpoint_config.get('enabled', False) and save_path:
        checkpoint_path = checkpoint_config.get('save_path', save_path)
        Path(checkpoint_path).mkdir(parents=True, exist_ok=True)

        checkpoint_callback = CheckpointCallback(
            save_freq=checkpoint_config.get('save_freq', 50000),
            save_path=checkpoint_path,
            name_prefix=checkpoint_config.get('name_prefix', f'{algorithm.lower()}_checkpoint'),
            save_replay_buffer=checkpoint_config.get('save_replay_buffer', False),
            save_vecnormalize=checkpoint_config.get('save_vecnormalize', True),
        )
        callbacks.append(checkpoint_callback)

    # Evaluation callback
    eval_config = config.get('evaluation', {})
    if eval_env is not None and eval_config.get('enabled', True):
        best_model_path = None
        if save_path:
            best_model_path = str(Path(save_path) / 'best_model')

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=best_model_path,
            log_path=save_path,
            eval_freq=max(eval_freq // config.get('n_envs', 1), 1),
            n_eval_episodes=n_eval_episodes,
            deterministic=eval_config.get('deterministic', True),
            render=False,
        )
        callbacks.append(eval_callback)

    # Early stopping
    early_stop_config = callback_config.get('early_stopping', {})
    if early_stop_config.get('enabled', False) and eval_env is not None:
        stop_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=early_stop_config.get('patience', 10),
            min_evals=early_stop_config.get('min_evals', 5),
            verbose=1,
        )
        # Need to wrap in EvalCallback
        if callbacks and isinstance(callbacks[-1], EvalCallback):
            callbacks[-1] = EvalCallback(
                eval_env,
                callback_after_eval=stop_callback,
                best_model_save_path=best_model_path if save_path else None,
                log_path=save_path,
                eval_freq=max(eval_freq // config.get('n_envs', 1), 1),
                n_eval_episodes=n_eval_episodes,
                deterministic=eval_config.get('deterministic', True),
            )

    return CallbackList(callbacks) if callbacks else None


def extract_hyperparameters(
    config: Dict,
    algorithm: str,
    env: gym.Env,
) -> Dict[str, Any]:
    """Extract algorithm-specific hyperparameters from config."""
    training = config.get('training', {})
    network = config.get('network', {})
    exploration = config.get('exploration', {})
    advanced = config.get('advanced', {})

    # Common parameters
    params = {
        'policy': network.get('policy_type', 'MlpPolicy'),
        'learning_rate': training.get('learning_rate', 3e-4),
        'gamma': training.get('gamma', 0.99),
    }

    # Build policy_kwargs
    policy_kwargs = {}

    # Network architecture
    if 'net_arch' in network:
        net_arch = network['net_arch']
        if isinstance(net_arch, list) and len(net_arch) > 0:
            if isinstance(net_arch[0], dict):
                # Already in correct format
                policy_kwargs['net_arch'] = net_arch
            else:
                policy_kwargs['net_arch'] = net_arch

    # Activation function
    if 'activation_fn' in network:
        activation_map = {
            'relu': torch.nn.ReLU,
            'tanh': torch.nn.Tanh,
            'elu': torch.nn.ELU,
            'leaky_relu': torch.nn.LeakyReLU,
        }
        act_name = network['activation_fn'].lower()
        if act_name in activation_map:
            policy_kwargs['activation_fn'] = activation_map[act_name]

    # Orthogonal initialization
    if network.get('ortho_init', False):
        policy_kwargs['ortho_init'] = True

    # Log std init for continuous policies
    if 'log_std_init' in network:
        policy_kwargs['log_std_init'] = network['log_std_init']

    if policy_kwargs:
        params['policy_kwargs'] = policy_kwargs

    # Algorithm-specific parameters
    if algorithm == 'DQN':
        params.update(_extract_dqn_params(training, exploration, network))
    elif algorithm == 'A2C':
        params.update(_extract_a2c_params(training, network))
    elif algorithm == 'PPO':
        params.update(_extract_ppo_params(training, network))
    elif algorithm in ('SAC', 'TQC'):
        params.update(_extract_sac_params(training, network, algorithm))
    elif algorithm in ('TD3', 'DDPG'):
        params.update(_extract_td3_ddpg_params(training, network, env, algorithm))
    elif algorithm == 'QR-DQN':
        params.update(_extract_qrdqn_params(training, exploration))
    elif algorithm == 'TRPO':
        params.update(_extract_trpo_params(training, network))
    elif algorithm == 'ARS':
        params.update(_extract_ars_params(training, network))
    elif algorithm == 'RecurrentPPO':
        params.update(_extract_recurrent_ppo_params(training, network))

    return params


def _extract_dqn_params(training: Dict, exploration: Dict, network: Dict) -> Dict:
    """Extract DQN-specific parameters."""
    params = {
        'buffer_size': training.get('buffer_size', 100000),
        'learning_starts': training.get('learning_starts', 50000),
        'batch_size': training.get('batch_size', 32),
        'tau': training.get('tau', 1.0),
        'train_freq': training.get('train_freq', 4),
        'gradient_steps': training.get('gradient_steps', 1),
        'target_update_interval': training.get('target_update_interval', 10000),
        'exploration_initial_eps': exploration.get('exploration_initial_eps', 1.0),
        'exploration_final_eps': exploration.get('exploration_final_eps', 0.05),
        'exploration_fraction': exploration.get('exploration_fraction', 0.1),
        'optimize_memory_usage': training.get('optimize_memory_usage', False),
    }
    return params


def _extract_a2c_params(training: Dict, network: Dict) -> Dict:
    """Extract A2C-specific parameters."""
    params = {
        'n_steps': training.get('n_steps', 5),
        'vf_coef': training.get('vf_coef', 0.5),
        'ent_coef': training.get('ent_coef', 0.0),
        'max_grad_norm': training.get('max_grad_norm', 0.5),
        'rms_prop_eps': training.get('rms_prop_eps', 1e-5),
        'use_rms_prop': training.get('use_rms_prop', True),
        'normalize_advantage': training.get('normalize_advantage', False),
    }
    if training.get('gae_lambda') is not None:
        params['gae_lambda'] = training['gae_lambda']
    return params


def _extract_ppo_params(training: Dict, network: Dict) -> Dict:
    """Extract PPO-specific parameters."""
    params = {
        'n_steps': training.get('n_steps', 2048),
        'n_epochs': training.get('n_epochs', 10),
        'batch_size': training.get('batch_size', 64),
        'gae_lambda': training.get('gae_lambda', 0.95),
        'clip_range': training.get('clip_range', 0.2),
        'vf_coef': training.get('vf_coef', 0.5),
        'ent_coef': training.get('ent_coef', 0.0),
        'max_grad_norm': training.get('max_grad_norm', 0.5),
        'normalize_advantage': training.get('normalize_advantage', True),
    }
    if training.get('clip_range_vf') is not None:
        params['clip_range_vf'] = training['clip_range_vf']
    if training.get('target_kl') is not None:
        params['target_kl'] = training['target_kl']
    return params


def _extract_sac_params(training: Dict, network: Dict, algorithm: str) -> Dict:
    """Extract SAC/TQC-specific parameters."""
    params = {
        'buffer_size': training.get('buffer_size', 1000000),
        'learning_starts': training.get('learning_starts', 100),
        'batch_size': training.get('batch_size', 256),
        'tau': training.get('tau', 0.005),
        'train_freq': training.get('train_freq', 1),
        'gradient_steps': training.get('gradient_steps', 1),
        'ent_coef': training.get('ent_coef', 'auto'),
        'target_entropy': training.get('target_entropy', 'auto'),
        'use_sde': training.get('use_sde', False),
        'sde_sample_freq': training.get('sde_sample_freq', -1),
    }

    # TQC-specific
    if algorithm == 'TQC':
        params['n_quantiles'] = training.get('n_quantiles', 25)
        params['top_quantiles_to_drop_per_net'] = training.get('top_quantiles_to_drop', 2)

    return params


def _extract_td3_ddpg_params(
    training: Dict,
    network: Dict,
    env: gym.Env,
    algorithm: str
) -> Dict:
    """Extract TD3/DDPG-specific parameters."""
    params = {
        'buffer_size': training.get('buffer_size', 1000000),
        'learning_starts': training.get('learning_starts', 100),
        'batch_size': training.get('batch_size', 100),
        'tau': training.get('tau', 0.005),
        'train_freq': training.get('train_freq', 1),
        'gradient_steps': training.get('gradient_steps', -1),
    }

    # TD3-specific
    if algorithm == 'TD3':
        params['policy_delay'] = training.get('policy_delay', 2)
        params['target_policy_noise'] = training.get('target_policy_noise', 0.2)
        params['target_noise_clip'] = training.get('target_noise_clip', 0.5)

    # Action noise
    noise_type = training.get('action_noise_type', 'normal')
    noise_std = training.get('action_noise_std', 0.1)

    if hasattr(env, 'action_space'):
        n_actions = env.action_space.shape[-1]

        if noise_type == 'ornstein-uhlenbeck':
            params['action_noise'] = OrnsteinUhlenbeckActionNoise(
                mean=np.zeros(n_actions),
                sigma=training.get('ou_sigma', 0.2) * np.ones(n_actions),
                theta=training.get('ou_theta', 0.15),
            )
        else:
            params['action_noise'] = NormalActionNoise(
                mean=np.zeros(n_actions),
                sigma=noise_std * np.ones(n_actions),
            )

    return params


def _extract_qrdqn_params(training: Dict, exploration: Dict) -> Dict:
    """Extract QR-DQN-specific parameters."""
    params = _extract_dqn_params(training, exploration, {})
    params['n_quantiles'] = training.get('n_quantiles', 200)
    return params


def _extract_trpo_params(training: Dict, network: Dict) -> Dict:
    """Extract TRPO-specific parameters."""
    params = {
        'n_steps': training.get('n_steps', 2048),
        'batch_size': training.get('batch_size', 128),
        'gae_lambda': training.get('gae_lambda', 0.95),
        'target_kl': training.get('target_kl', 0.01),
        'cg_max_steps': training.get('cg_max_steps', 15),
        'cg_damping': training.get('cg_damping', 0.1),
        'line_search_max_iter': training.get('line_search_max_iter', 10),
        'line_search_shrinking_factor': training.get('line_search_shrinking_factor', 0.8),
        'n_critic_updates': training.get('n_critic_updates', 10),
        'normalize_advantage': training.get('normalize_advantage', True),
    }
    return params


def _extract_ars_params(training: Dict, network: Dict) -> Dict:
    """Extract ARS-specific parameters."""
    params = {
        'n_delta': training.get('n_delta', 8),
        'n_top': training.get('n_top_directions', 8),
        'learning_rate': training.get('learning_rate', 0.02),
        'delta_std': training.get('delta_std', 0.03),
        'alive_bonus_offset': training.get('alive_bonus_offset', 0.0),
    }
    return params


def _extract_recurrent_ppo_params(training: Dict, network: Dict) -> Dict:
    """Extract RecurrentPPO-specific parameters."""
    params = _extract_ppo_params(training, network)

    # Update policy kwargs for LSTM
    if 'policy_kwargs' not in params:
        params['policy_kwargs'] = {}

    params['policy_kwargs'].update({
        'lstm_hidden_size': network.get('lstm_hidden_size', 64),
        'n_lstm_layers': network.get('n_lstm_layers', 1),
        'shared_lstm': network.get('shared_lstm', True),
        'enable_critic_lstm': network.get('enable_critic_lstm', True),
    })

    return params


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


# Convenience functions for quick training
def train_dqn(env, config_path: str, **kwargs):
    """Train DQN agent."""
    return train_rl_agent(env, 'DQN', config_path, **kwargs)


def train_ppo(env, config_path: str, **kwargs):
    """Train PPO agent."""
    return train_rl_agent(env, 'PPO', config_path, **kwargs)


def train_sac(env, config_path: str, **kwargs):
    """Train SAC agent."""
    return train_rl_agent(env, 'SAC', config_path, **kwargs)


def train_td3(env, config_path: str, **kwargs):
    """Train TD3 agent."""
    return train_rl_agent(env, 'TD3', config_path, **kwargs)


if __name__ == '__main__':
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description='Train RL agent')
    parser.add_argument('--env', type=str, required=True, help='Environment ID')
    parser.add_argument('--algo', type=str, required=True, help='Algorithm name')
    parser.add_argument('--config', type=str, required=True, help='Config path')
    parser.add_argument('--save-path', type=str, default='./models/', help='Save path')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--verbose', type=int, default=1, help='Verbosity')

    args = parser.parse_args()

    model, stats = train_rl_agent(
        env=args.env,
        algorithm=args.algo,
        config_path=args.config,
        save_path=args.save_path,
        seed=args.seed,
        verbose=args.verbose,
    )

    print(f"\nTraining complete!")
    print(f"Stats: {stats}")
