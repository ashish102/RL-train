"""
Custom callbacks for RL training.
"""

import numpy as np
import time
from pathlib import Path
from typing import Optional, Dict, Any

from stable_baselines3.common.callbacks import BaseCallback, EvalCallback


class ProgressCallback(BaseCallback):
    """
    Callback for displaying training progress with additional metrics.
    """

    def __init__(
        self,
        check_freq: int = 1000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.start_time = None
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_training_start(self):
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0 and self.verbose >= 1:
            elapsed = time.time() - self.start_time
            fps = self.num_timesteps / elapsed

            # Get episode info if available
            if len(self.model.ep_info_buffer) > 0:
                ep_rewards = [ep['r'] for ep in self.model.ep_info_buffer]
                ep_lengths = [ep['l'] for ep in self.model.ep_info_buffer]
                mean_reward = np.mean(ep_rewards)
                mean_length = np.mean(ep_lengths)

                print(
                    f"Steps: {self.num_timesteps:,} | "
                    f"Episodes: {len(ep_rewards)} | "
                    f"Mean reward: {mean_reward:.2f} | "
                    f"Mean length: {mean_length:.0f} | "
                    f"FPS: {fps:.0f}"
                )
            else:
                print(f"Steps: {self.num_timesteps:,} | FPS: {fps:.0f}")

        return True


class SaveBestModelCallback(BaseCallback):
    """
    Callback to save model when a new best reward is achieved.
    """

    def __init__(
        self,
        check_freq: int = 1000,
        save_path: str = './best_model',
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = Path(save_path)
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep['r'] for ep in self.model.ep_info_buffer])

                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    self.save_path.parent.mkdir(parents=True, exist_ok=True)
                    self.model.save(str(self.save_path))

                    if self.verbose >= 1:
                        print(f"New best model saved! Mean reward: {mean_reward:.2f}")

        return True


class TensorBoardCallback(BaseCallback):
    """
    Custom TensorBoard logging callback with additional metrics.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        # Log custom metrics
        if len(self.model.ep_info_buffer) > 0:
            self.logger.record(
                'rollout/ep_rew_mean',
                np.mean([ep['r'] for ep in self.model.ep_info_buffer])
            )
            self.logger.record(
                'rollout/ep_len_mean',
                np.mean([ep['l'] for ep in self.model.ep_info_buffer])
            )

        return True


class StopTrainingOnRewardThreshold(BaseCallback):
    """
    Stop training when mean reward exceeds threshold.
    """

    def __init__(
        self,
        reward_threshold: float,
        check_freq: int = 1000,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.reward_threshold = reward_threshold
        self.check_freq = check_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep['r'] for ep in self.model.ep_info_buffer])

                if mean_reward >= self.reward_threshold:
                    if self.verbose >= 1:
                        print(
                            f"Stopping training: mean reward {mean_reward:.2f} "
                            f">= threshold {self.reward_threshold:.2f}"
                        )
                    return False

        return True


class LearningRateScheduleCallback(BaseCallback):
    """
    Callback for custom learning rate scheduling.
    """

    def __init__(
        self,
        schedule_type: str = 'linear',
        initial_lr: float = 3e-4,
        final_lr: float = 1e-5,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.schedule_type = schedule_type
        self.initial_lr = initial_lr
        self.final_lr = final_lr

    def _on_step(self) -> bool:
        progress = 1.0 - (self.num_timesteps / self.model._total_timesteps)

        if self.schedule_type == 'linear':
            new_lr = self.final_lr + progress * (self.initial_lr - self.final_lr)
        elif self.schedule_type == 'exponential':
            decay = (self.final_lr / self.initial_lr) ** (1 - progress)
            new_lr = self.initial_lr * decay
        else:
            new_lr = self.initial_lr

        # Update learning rate
        for param_group in self.model.policy.optimizer.param_groups:
            param_group['lr'] = new_lr

        return True


class MetricsCallback(BaseCallback):
    """
    Callback for tracking and saving detailed metrics.
    """

    def __init__(
        self,
        save_path: Optional[str] = None,
        save_freq: int = 10000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.save_path = Path(save_path) if save_path else None
        self.save_freq = save_freq
        self.metrics = {
            'timesteps': [],
            'episode_rewards': [],
            'episode_lengths': [],
            'time_elapsed': [],
        }
        self.start_time = None

    def _on_training_start(self):
        self.start_time = time.time()

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            elapsed = time.time() - self.start_time

            self.metrics['timesteps'].append(self.num_timesteps)
            self.metrics['time_elapsed'].append(elapsed)

            if len(self.model.ep_info_buffer) > 0:
                self.metrics['episode_rewards'].append(
                    np.mean([ep['r'] for ep in self.model.ep_info_buffer])
                )
                self.metrics['episode_lengths'].append(
                    np.mean([ep['l'] for ep in self.model.ep_info_buffer])
                )
            else:
                self.metrics['episode_rewards'].append(np.nan)
                self.metrics['episode_lengths'].append(np.nan)

            # Save metrics
            if self.save_path:
                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                import json
                with open(self.save_path, 'w') as f:
                    json.dump(self.metrics, f)

        return True

    def get_metrics(self) -> Dict[str, Any]:
        return self.metrics


class ActionDistributionCallback(BaseCallback):
    """
    Callback for logging action distribution statistics.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.actions = []

    def _on_step(self) -> bool:
        # Collect actions
        if hasattr(self.locals, 'actions'):
            self.actions.extend(self.locals['actions'].flatten().tolist())

        if self.n_calls % self.log_freq == 0 and len(self.actions) > 0:
            actions_array = np.array(self.actions)

            self.logger.record('actions/mean', np.mean(actions_array))
            self.logger.record('actions/std', np.std(actions_array))
            self.logger.record('actions/min', np.min(actions_array))
            self.logger.record('actions/max', np.max(actions_array))

            self.actions = []

        return True


class GradientMonitorCallback(BaseCallback):
    """
    Callback for monitoring gradient statistics.
    """

    def __init__(self, log_freq: int = 1000, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            # Get gradient norms
            total_norm = 0.0
            for param in self.model.policy.parameters():
                if param.grad is not None:
                    param_norm = param.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2

            total_norm = total_norm ** 0.5
            self.logger.record('train/gradient_norm', total_norm)

        return True
