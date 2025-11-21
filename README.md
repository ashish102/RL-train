# RL Trainer

Universal training entrypoint for 11 Stable-Baselines3 and SB3-Contrib algorithms with YAML-driven hyperparameters.

## Quickstart
1. Pick a config (e.g., `configs/ppo/balanced.yaml`). Each config includes presets (fast/balanced/best) and inline guidance.
2. Train:
```bash
python examples/train_cartpole.py
```
Or programmatically import `train_rl_agent` from `rl_trainer`.

## Supported Algorithms
DQN, A2C, PPO, SAC, TD3, DDPG, QR-DQN, TQC, TRPO, ARS, RecurrentPPO (sb3-contrib required for the last five).

## Notes
- Configs use `use_preset` to choose hyperparameter presets.
- Set `normalize_observations`/`normalize_reward` in `advanced` to enable `VecNormalize`.
- Checkpoints and evaluation behavior are controlled via the `callbacks` and `evaluation` sections.
