import gymnasium as gym
from pathlib import Path

from rl_trainer import train_rl_agent


def main():
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")
    config_path = Path("configs/ppo/balanced.yaml")

    model, stats = train_rl_agent(
        env=env,
        algorithm="PPO",
        config_path=str(config_path),
        save_path="./models/ppo/",
        tensorboard_log="./runs/ppo/",
        eval_env=eval_env,
        eval_freq=10000,
        n_eval_episodes=5,
        verbose=1,
        seed=42,
    )

    print("Training finished.")
    print(stats)


if __name__ == "__main__":
    main()
