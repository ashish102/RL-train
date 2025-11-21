"""
Universal RL training entrypoint supporting 11 SB3 / SB3-Contrib algorithms.

Key features:
- YAML-driven hyperparameters with optional presets
- Environment preparation (Monitor, DummyVecEnv, optional VecNormalize)
- Checkpointing, evaluation, and optional early stopping callbacks
- TensorBoard logging and reproducibility hooks
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import A2C, DDPG, DQN, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize
import torch.nn as nn

# SB3-Contrib imports (optional)
try:
    from sb3_contrib import ARS, QRDQN, RecurrentPPO, TQC, TRPO

    SB3_CONTRIB_AVAILABLE = True
except ImportError:  # pragma: no cover - runtime warning is enough
    SB3_CONTRIB_AVAILABLE = False
    ARS = QRDQN = RecurrentPPO = TQC = TRPO = None

# Public mapping of algorithm names -> classes
SUPPORTED_ALGORITHMS: Dict[str, Any] = {
    "DQN": DQN,
    "A2C": A2C,
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
}

if SB3_CONTRIB_AVAILABLE:
    SUPPORTED_ALGORITHMS.update(
        {
            "QR-DQN": QRDQN,
            "TQC": TQC,
            "TRPO": TRPO,
            "ARS": ARS,
            "RecurrentPPO": RecurrentPPO,
        }
    )


def train_rl_agent(
    env: gym.Env,
    algorithm: str,
    config_path: str,
    save_path: Optional[str] = None,
    tensorboard_log: Optional[str] = None,
    eval_env: Optional[gym.Env] = None,
    eval_freq: int = 10000,
    n_eval_episodes: int = 5,
    verbose: int = 1,
    seed: Optional[int] = None,
) -> Tuple[BaseAlgorithm, Dict[str, Any]]:
    """
    Train an RL agent with specified algorithm and configuration.

    Args:
        env: Gymnasium environment (or vectorized env)
        algorithm: Algorithm name (case-insensitive)
        config_path: Path to YAML configuration file
        save_path: Path to save trained model (optional)
        tensorboard_log: Path for TensorBoard logs (optional)
        eval_env: Separate environment for evaluation (optional)
        eval_freq: Evaluate agent every eval_freq steps
        n_eval_episodes: Number of episodes for evaluation
        verbose: Verbosity level (0: none, 1: info, 2: debug)
        seed: Random seed for reproducibility

    Returns:
        model: Trained RL agent
        training_stats: Dictionary with training statistics
    """

    config = load_config(config_path)
    algo_key, algo_class = get_algorithm_class(algorithm)

    if seed is not None:
        set_random_seed(seed)

    # Prepare environments
    env = prepare_environment(env, config, seed)
    prepared_eval_env = None
    if eval_env is not None:
        prepared_eval_env = prepare_environment(eval_env, config, seed, for_evaluation=True, training_env=env)

    # Build callbacks
    callbacks = create_callbacks(
        config=config,
        save_path=save_path,
        eval_env=prepared_eval_env,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
    )

    # Extract model kwargs
    model_kwargs = extract_model_kwargs(config, algo_key, env)
    model_kwargs.update(
        {
            "verbose": verbose,
            "seed": seed,
            "tensorboard_log": tensorboard_log,
            "device": config.get("advanced", {}).get("device", "auto"),
        }
    )

    # Create model instance
    model: BaseAlgorithm = algo_class(env=env, **model_kwargs)

    # Train
    total_timesteps = int(config["training"]["total_timesteps"])
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks if callbacks.callbacks else None,
        progress_bar=True,
    )

    # Save final model
    if save_path:
        final_path = Path(save_path)
        final_path.mkdir(parents=True, exist_ok=True)
        model.save(final_path / f"{algo_key.lower()}_final")

    # Evaluate final policy if eval env was provided
    training_stats: Dict[str, Any] = {"total_timesteps": total_timesteps}
    if prepared_eval_env is not None:
        mean_reward, std_reward = evaluate_policy(
            model,
            prepared_eval_env,
            n_eval_episodes=n_eval_episodes,
            deterministic=config.get("evaluation", {}).get("deterministic", True),
        )
        training_stats.update({"mean_reward": mean_reward, "std_reward": std_reward})

    return model, training_stats


# --------------------------------------------------------------------------- #
# Configuration helpers
# --------------------------------------------------------------------------- #


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration, applying preset overrides if requested."""
    with open(config_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = yaml.safe_load(f)

    # Allow optional preset merge: set `use_preset: fast` to apply overrides
    preset_name = config.get("use_preset")
    if preset_name:
        presets = config.get("presets", {})
        if preset_name not in presets:
            available = ", ".join(presets.keys())
            raise ValueError(f"Preset '{preset_name}' not found. Available: {available}")
        config = deep_merge(config, presets[preset_name])
    return config


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive merge where override values take precedence."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def get_algorithm_class(algorithm: str) -> Tuple[str, Any]:
    algo_key = algorithm.upper()
    if algo_key not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Algorithm '{algorithm}' not supported. Available: {', '.join(SUPPORTED_ALGORITHMS)}")
    algo_class = SUPPORTED_ALGORITHMS[algo_key]
    if algo_class is None:
        raise ImportError(
            f"Algorithm '{algo_key}' requires sb3-contrib. Install with `pip install sb3-contrib` to enable."
        )
    return algo_key, algo_class


# --------------------------------------------------------------------------- #
# Environment preparation
# --------------------------------------------------------------------------- #


def prepare_environment(
    env: gym.Env,
    config: Dict[str, Any],
    seed: Optional[int],
    for_evaluation: bool = False,
    training_env: Optional[VecEnv] = None,
) -> VecEnv:
    """Wrap env with Monitor, DummyVecEnv, and optional VecNormalize."""
    if not isinstance(env, VecEnv):
        env = Monitor(env)  # type: ignore[assignment]
        env = DummyVecEnv([lambda: env])

    if seed is not None:
        env.seed(seed)
        env.action_space.seed(seed)

    norm_cfg = config.get("advanced", {})
    normalize_obs = norm_cfg.get("normalize_observations", False)
    normalize_reward = norm_cfg.get("normalize_reward", False)

    if normalize_obs or normalize_reward:
        if for_evaluation and isinstance(training_env, VecNormalize):
            # Share statistics with training VecNormalize wrapper
            env = VecNormalize(
                env,
                training=not for_evaluation,
                norm_obs=normalize_obs,
                norm_reward=normalize_reward,
                clip_obs=10.0,
                clip_reward=10.0,
            )
            env.obs_rms = training_env.obs_rms
            env.ret_rms = training_env.ret_rms
        elif not for_evaluation and not isinstance(env, VecNormalize):
            env = VecNormalize(
                env,
                training=True,
                norm_obs=normalize_obs,
                norm_reward=normalize_reward,
                clip_obs=10.0,
                clip_reward=10.0,
            )
    return env


# --------------------------------------------------------------------------- #
# Callback builders
# --------------------------------------------------------------------------- #


def create_callbacks(
    config: Dict[str, Any],
    save_path: Optional[str],
    eval_env: Optional[VecEnv],
    eval_freq: int,
    n_eval_episodes: int,
) -> CallbackList:
    from stable_baselines3.common.callbacks import (
        CheckpointCallback,
        EvalCallback,
        StopTrainingOnNoModelImprovement,
    )

    cb_list = []
    callbacks_cfg = config.get("callbacks", {})

    # Checkpointing
    checkpoint_cfg = callbacks_cfg.get("checkpoint", {})
    if checkpoint_cfg.get("enabled", False):
        checkpoint_dir = Path(checkpoint_cfg.get("save_path", "./checkpoints/"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        cb_list.append(
            CheckpointCallback(
                save_freq=int(checkpoint_cfg.get("save_freq", 50000)),
                save_path=str(checkpoint_dir),
                name_prefix=checkpoint_cfg.get("name_prefix", "model"),
            )
        )

    # Early stopping uses evaluation callback
    early_stop_cfg = callbacks_cfg.get("early_stopping", {})
    early_stop_cb = None
    if early_stop_cfg.get("enabled", False):
        early_stop_cb = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=int(early_stop_cfg.get("patience", 10)),
            min_evals=int(early_stop_cfg.get("min_evals", 1)),
            verbose=1,
        )

    # Evaluation callback
    eval_cfg = config.get("evaluation", {})
    if eval_env is not None and eval_cfg.get("enabled", True):
        best_path = save_path or eval_cfg.get("best_model_save_path", "./best_models/")
        Path(best_path).mkdir(parents=True, exist_ok=True)
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(best_path),
            log_path=str(best_path),
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=eval_cfg.get("deterministic", True),
            render=eval_cfg.get("render", False),
            callback_on_new_best=early_stop_cb,
        )
        cb_list.append(eval_cb)
    elif early_stop_cb is not None:
        # Early stop requires evaluation metrics
        raise ValueError("early_stopping is enabled but no eval_env provided. Disable or set eval_env.")

    return CallbackList(cb_list)


# --------------------------------------------------------------------------- #
# Hyperparameter extraction
# --------------------------------------------------------------------------- #


def extract_model_kwargs(config: Dict[str, Any], algo_key: str, env: VecEnv) -> Dict[str, Any]:
    training_params = config.get("training", {})
    exploration_params = config.get("exploration", {})
    advanced_params = config.get("advanced", {})
    network_params = config.get("network", {})

    # Build policy kwargs
    policy_kwargs = build_policy_kwargs(network_params, algo_key)

    candidate: Dict[str, Any] = {}
    candidate.update(training_params)
    candidate.update(exploration_params)
    candidate.update({k: v for k, v in advanced_params.items() if k not in {"device", "normalize_observations", "normalize_reward"}})
    candidate["policy"] = network_params.get("policy_type", "MlpPolicy")
    if policy_kwargs:
        candidate["policy_kwargs"] = policy_kwargs

    # Action noise for deterministic actors
    if algo_key in {"TD3", "DDPG"}:
        noise = build_action_noise(env, training_params)
        if noise is not None:
            candidate["action_noise"] = noise

    # Filter by algorithm __init__ signature to avoid unsupported keys
    algo_class = SUPPORTED_ALGORITHMS[algo_key]
    allowed_args = set(inspect.signature(algo_class.__init__).parameters.keys()) - {"self"}
    model_kwargs = {k: v for k, v in candidate.items() if k in allowed_args}

    return model_kwargs


def build_action_noise(env: VecEnv, training_params: Dict[str, Any]):
    noise_std = training_params.get("action_noise_std")
    if noise_std is None:
        return None

    noise_type = training_params.get("action_noise_type", "normal")
    action_dim = int(np.prod(env.action_space.shape))
    mean = np.zeros(action_dim)
    sigma = noise_std * np.ones(action_dim)

    if noise_type == "ornstein-uhlenbeck":
        theta = training_params.get("ou_theta", 0.15)
        dt = 1e-2
        sigma_ou = training_params.get("ou_sigma", 0.2)
        return OrnsteinUhlenbeckActionNoise(mean=mean, sigma=sigma_ou * np.ones(action_dim), theta=theta, dt=dt)
    return NormalActionNoise(mean=mean, sigma=sigma)


def build_policy_kwargs(network_params: Dict[str, Any], algo_key: str) -> Dict[str, Any]:
    """Map network settings to SB3 policy_kwargs."""
    activation = network_params.get("activation_fn")
    activation_fn = get_activation_fn(activation)

    policy_kwargs: Dict[str, Any] = {}
    if network_params.get("net_arch") is not None:
        policy_kwargs["net_arch"] = network_params["net_arch"]
    if activation_fn is not None:
        policy_kwargs["activation_fn"] = activation_fn

    for key in ("ortho_init", "log_std_init", "share_features_extractor", "normalize_images"):
        if key in network_params:
            policy_kwargs[key] = network_params[key]

    # Algorithm specific kwargs
    if algo_key == "DQN":
        if "use_dueling_dqn" in network_params:
            policy_kwargs["dueling"] = bool(network_params["use_dueling_dqn"])
    if algo_key in {"A2C", "PPO"}:
        for name in ("net_arch", "actor_net_arch", "critic_net_arch"):
            if name in network_params:
                policy_kwargs[name] = network_params[name]
    if algo_key in {"SAC", "TD3", "DDPG", "TQC"}:
        for key in ("net_arch", "n_critics"):
            if key in network_params:
                policy_kwargs[key] = network_params[key]
    if algo_key == "RecurrentPPO":
        lstm_keys = (
            "lstm_hidden_size",
            "n_lstm_layers",
            "shared_lstm",
            "enable_critic_lstm",
            "lstm_kwargs",
            "mlp_extractor_net_arch",
            "net_arch",
        )
        for key in lstm_keys:
            if key in network_params:
                policy_kwargs[key] = network_params[key]
    return policy_kwargs


def get_activation_fn(name: Optional[str]):
    if name is None:
        return None
    name = str(name).lower()
    mapping = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "elu": nn.ELU,
        "leaky_relu": nn.LeakyReLU,
        "sigmoid": nn.Sigmoid,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported activation_fn '{name}'. Supported: {', '.join(mapping.keys())}")
    return mapping[name]
