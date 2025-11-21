"""
Example: Train agents on CartPole-v1 (discrete action space)

This example demonstrates training different algorithms on CartPole.
CartPole is a simple discrete control task.
"""

import gymnasium as gym
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl_trainer import train_rl_agent, print_env_info


def train_dqn_cartpole():
    """Train DQN on CartPole."""
    env = gym.make('CartPole-v1')
    print_env_info(env)

    model, stats = train_rl_agent(
        env='CartPole-v1',
        algorithm='DQN',
        config_path='../configs/dqn/balanced.yaml',
        save_path='./models/cartpole_dqn/',
        tensorboard_log='./tensorboard/cartpole_dqn/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nDQN Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


def train_ppo_cartpole():
    """Train PPO on CartPole."""
    model, stats = train_rl_agent(
        env='CartPole-v1',
        algorithm='PPO',
        config_path='../configs/ppo/balanced.yaml',
        save_path='./models/cartpole_ppo/',
        tensorboard_log='./tensorboard/cartpole_ppo/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nPPO Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


def train_a2c_cartpole():
    """Train A2C on CartPole."""
    model, stats = train_rl_agent(
        env='CartPole-v1',
        algorithm='A2C',
        config_path='../configs/a2c/balanced.yaml',
        save_path='./models/cartpole_a2c/',
        tensorboard_log='./tensorboard/cartpole_a2c/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nA2C Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    return model, stats


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train on CartPole')
    parser.add_argument(
        '--algo',
        type=str,
        default='ppo',
        choices=['dqn', 'ppo', 'a2c'],
        help='Algorithm to use'
    )
    args = parser.parse_args()

    if args.algo == 'dqn':
        train_dqn_cartpole()
    elif args.algo == 'ppo':
        train_ppo_cartpole()
    elif args.algo == 'a2c':
        train_a2c_cartpole()
