"""
Example: Train agents on continuous control tasks

This example demonstrates training SAC, TD3, and PPO on continuous
action space environments like Pendulum or MuJoCo tasks.
"""

import gymnasium as gym
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl_trainer import train_rl_agent, print_env_info


def train_sac_pendulum():
    """Train SAC on Pendulum-v1."""
    env = gym.make('Pendulum-v1')
    print_env_info(env)

    model, stats = train_rl_agent(
        env='Pendulum-v1',
        algorithm='SAC',
        config_path='../configs/sac/balanced.yaml',
        save_path='./models/pendulum_sac/',
        tensorboard_log='./tensorboard/pendulum_sac/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nSAC Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


def train_td3_pendulum():
    """Train TD3 on Pendulum-v1."""
    model, stats = train_rl_agent(
        env='Pendulum-v1',
        algorithm='TD3',
        config_path='../configs/td3/balanced.yaml',
        save_path='./models/pendulum_td3/',
        tensorboard_log='./tensorboard/pendulum_td3/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nTD3 Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


def train_ppo_pendulum():
    """Train PPO on Pendulum-v1 (PPO works on both discrete and continuous)."""
    model, stats = train_rl_agent(
        env='Pendulum-v1',
        algorithm='PPO',
        config_path='../configs/ppo/balanced.yaml',
        save_path='./models/pendulum_ppo/',
        tensorboard_log='./tensorboard/pendulum_ppo/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nPPO Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


def train_tqc_pendulum():
    """Train TQC on Pendulum-v1 (requires sb3-contrib)."""
    try:
        model, stats = train_rl_agent(
            env='Pendulum-v1',
            algorithm='TQC',
            config_path='../configs/tqc/balanced.yaml',
            save_path='./models/pendulum_tqc/',
            tensorboard_log='./tensorboard/pendulum_tqc/',
            eval_freq=5000,
            n_eval_episodes=10,
            verbose=1,
            seed=42,
        )

        print(f"\nTQC Training Results:")
        print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
        print(f"  Training time: {stats['training_time_formatted']}")

        return model, stats
    except ImportError:
        print("TQC requires sb3-contrib. Install with: pip install sb3-contrib")
        return None, None


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train on continuous control')
    parser.add_argument(
        '--algo',
        type=str,
        default='sac',
        choices=['sac', 'td3', 'ppo', 'tqc'],
        help='Algorithm to use'
    )
    parser.add_argument(
        '--env',
        type=str,
        default='Pendulum-v1',
        help='Environment ID'
    )
    args = parser.parse_args()

    if args.algo == 'sac':
        train_sac_pendulum()
    elif args.algo == 'td3':
        train_td3_pendulum()
    elif args.algo == 'ppo':
        train_ppo_pendulum()
    elif args.algo == 'tqc':
        train_tqc_pendulum()
