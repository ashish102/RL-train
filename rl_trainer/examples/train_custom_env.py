"""
Example: Train on a custom environment

This example shows how to use the training framework with custom
Gymnasium environments and configurations.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rl_trainer import (
    train_rl_agent,
    create_env,
    evaluate_agent,
    print_env_info,
    get_recommended_algorithms,
)


class SimpleGridWorld(gym.Env):
    """
    Simple grid world environment for demonstration.

    The agent starts at (0, 0) and must reach (4, 4).
    Actions: 0=up, 1=down, 2=left, 3=right
    """

    def __init__(self):
        super().__init__()
        self.grid_size = 5
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0, high=self.grid_size - 1,
            shape=(2,), dtype=np.float32
        )
        self.goal = np.array([4, 4], dtype=np.float32)
        self.agent_pos = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = np.array([0, 0], dtype=np.float32)
        return self.agent_pos.copy(), {}

    def step(self, action):
        # Move agent
        if action == 0:  # up
            self.agent_pos[1] = min(self.agent_pos[1] + 1, self.grid_size - 1)
        elif action == 1:  # down
            self.agent_pos[1] = max(self.agent_pos[1] - 1, 0)
        elif action == 2:  # left
            self.agent_pos[0] = max(self.agent_pos[0] - 1, 0)
        elif action == 3:  # right
            self.agent_pos[0] = min(self.agent_pos[0] + 1, self.grid_size - 1)

        # Check if reached goal
        done = np.array_equal(self.agent_pos, self.goal)

        # Reward
        if done:
            reward = 100.0
        else:
            # Small negative reward for each step
            reward = -1.0

        return self.agent_pos.copy(), reward, done, False, {}


def train_on_custom_env():
    """Train PPO on custom grid world."""
    # Create custom environment
    env = SimpleGridWorld()
    print_env_info(env)

    # Get recommended algorithms
    recommended = get_recommended_algorithms(env)
    print(f"Recommended algorithms: {', '.join(recommended)}")

    # Train with PPO
    model, stats = train_rl_agent(
        env=env,
        algorithm='PPO',
        config_path='../configs/ppo/balanced.yaml',
        save_path='./models/gridworld_ppo/',
        tensorboard_log='./tensorboard/gridworld_ppo/',
        eval_freq=5000,
        n_eval_episodes=10,
        verbose=1,
        seed=42,
    )

    print(f"\nPPO Training Results on Custom Env:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")
    print(f"  Training time: {stats['training_time_formatted']}")

    # Evaluate the trained model
    eval_env = SimpleGridWorld()
    eval_stats = evaluate_agent(
        model,
        create_env(lambda: eval_env, n_envs=1),
        n_episodes=20,
        deterministic=True,
    )

    print(f"\nDetailed Evaluation:")
    print(f"  Mean reward: {eval_stats['mean_reward']:.2f} +/- {eval_stats['std_reward']:.2f}")
    print(f"  Min reward: {eval_stats['min_reward']:.2f}")
    print(f"  Max reward: {eval_stats['max_reward']:.2f}")
    print(f"  Mean episode length: {eval_stats['mean_length']:.1f}")

    return model, stats


def train_with_modified_config():
    """
    Example of training with programmatically modified configuration.
    """
    import yaml

    # Load base config
    config_path = '../configs/ppo/balanced.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Modify config
    config['training']['total_timesteps'] = 50000
    config['training']['learning_rate'] = 0.001
    config['network']['net_arch'] = [{'pi': [32, 32], 'vf': [32, 32]}]

    # Save modified config
    modified_config_path = './modified_ppo_config.yaml'
    with open(modified_config_path, 'w') as f:
        yaml.dump(config, f)

    # Train with modified config
    model, stats = train_rl_agent(
        env='CartPole-v1',
        algorithm='PPO',
        config_path=modified_config_path,
        save_path='./models/cartpole_modified/',
        verbose=1,
        seed=42,
    )

    print(f"\nModified Config Training Results:")
    print(f"  Mean reward: {stats.get('mean_reward', 'N/A'):.2f}")

    return model, stats


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train on custom environment')
    parser.add_argument(
        '--example',
        type=str,
        default='custom',
        choices=['custom', 'modified'],
        help='Which example to run'
    )
    args = parser.parse_args()

    if args.example == 'custom':
        train_on_custom_env()
    elif args.example == 'modified':
        train_with_modified_config()
