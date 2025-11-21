import json
from pathlib import Path

import pytest

trainer = pytest.importorskip("rl_trainer.trainer", reason="Trainer module required")
gym = pytest.importorskip("gymnasium", reason="gymnasium required for env utils")
pytest.importorskip("stable_baselines3", reason="stable-baselines3 required for helper tests")


class DummyEnv(gym.Env):
    """Simple deterministic env for testing wrappers."""

    metadata = {"render.modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=float)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=float)
        self._state = 0.0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._state = 0.0
        return self._get_obs(), {}

    def step(self, action):
        self._state += float(action[0])
        done = abs(self._state) > 1.0
        reward = 1.0
        return self._get_obs(), reward, done, False, {}

    def _get_obs(self):
        return [self._state]


def test_deep_merge_overrides_nested():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    override = {"b": {"c": 99}, "e": 10}
    merged = trainer.deep_merge(base, override)
    assert merged["a"] == 1
    assert merged["b"]["c"] == 99
    assert merged["b"]["d"] == 3
    assert merged["e"] == 10


def test_load_config_applies_preset(tmp_path):
    cfg = {
        "use_preset": "fast",
        "training": {"total_timesteps": 10, "gamma": 0.9},
        "presets": {"fast": {"training": {"gamma": 0.5}}},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(json.dumps(cfg))
    loaded = trainer.load_config(str(cfg_path))
    assert loaded["training"]["total_timesteps"] == 10
    assert loaded["training"]["gamma"] == 0.5


def test_get_algorithm_class_known():
    key, algo = trainer.get_algorithm_class("ppo")
    assert key == "PPO"
    assert algo is not None


def test_get_algorithm_class_unknown():
    with pytest.raises(ValueError):
        trainer.get_algorithm_class("nonexistent")


def test_prepare_environment_wraps_and_normalizes():
    env = DummyEnv()
    cfg = {"advanced": {"normalize_observations": True, "normalize_reward": True}}
    wrapped = trainer.prepare_environment(env, cfg, seed=123)
    from stable_baselines3.common.vec_env import VecNormalize

    assert isinstance(wrapped, VecNormalize)
    assert wrapped.num_envs == 1


def test_create_callbacks_builds_checkpoint_and_eval(tmp_path):
    env = trainer.prepare_environment(DummyEnv(), {"advanced": {}}, seed=0)
    cfg = {
        "callbacks": {
            "checkpoint": {"enabled": True, "save_freq": 1, "save_path": str(tmp_path), "name_prefix": "chk"}
        },
        "evaluation": {"enabled": True, "deterministic": True},
    }
    cb_list = trainer.create_callbacks(cfg, save_path=str(tmp_path), eval_env=env, eval_freq=1, n_eval_episodes=1)
    names = [cb.__class__.__name__ for cb in cb_list.callbacks]
    assert "CheckpointCallback" in names
    assert "EvalCallback" in names


def test_build_action_noise_supports_normal_and_ou():
    env = trainer.prepare_environment(DummyEnv(), {"advanced": {}}, seed=0)
    normal_noise = trainer.build_action_noise(env, {"action_noise_std": 0.1, "action_noise_type": "normal"})
    ou_noise = trainer.build_action_noise(
        env, {"action_noise_std": 0.2, "action_noise_type": "ornstein-uhlenbeck", "ou_theta": 0.5, "ou_sigma": 0.3}
    )
    from stable_baselines3.common.noise import NormalActionNoise, OrnsteinUhlenbeckActionNoise

    assert isinstance(normal_noise, NormalActionNoise)
    assert isinstance(ou_noise, OrnsteinUhlenbeckActionNoise)


def test_build_policy_kwargs_handles_activation_and_dueling():
    cfg = {"net_arch": [64, 64], "activation_fn": "relu", "use_dueling_dqn": True}
    kwargs = trainer.build_policy_kwargs(cfg, algo_key="DQN")
    assert kwargs["activation_fn"].__name__ == "ReLU"
    assert kwargs["dueling"] is True


def test_extract_model_kwargs_filters_unknown_keys():
    env = trainer.prepare_environment(DummyEnv(), {"advanced": {}}, seed=0)
    cfg = {
        "training": {"learning_rate": 0.001, "unknown_param": 123},
        "network": {"policy_type": "MlpPolicy"},
        "advanced": {},
    }
    kwargs = trainer.extract_model_kwargs(cfg, algo_key="PPO", env=env)
    assert "learning_rate" in kwargs
    assert "unknown_param" not in kwargs  # filtered by __init__ signature


def test_get_activation_fn_invalid():
    with pytest.raises(ValueError):
        trainer.get_activation_fn("not_real")


def test_train_rl_agent_with_fake_algorithm(monkeypatch, tmp_path):
    class FakeAlgo:
        def __init__(self, env, **kwargs):
            self.env = env
            self.kwargs = kwargs
            self.learn_calls = []
            self.saved_path = None

        def learn(self, total_timesteps, callback=None, progress_bar=False):
            self.learn_calls.append(total_timesteps)
            return self

        def save(self, path):
            self.saved_path = path

    def fake_evaluate_policy(model, eval_env, n_eval_episodes, deterministic=True):
        return 42.0, 1.0

    monkeypatch.setitem(trainer.SUPPORTED_ALGORITHMS, "FAKE", FakeAlgo)
    monkeypatch.setattr(trainer, "evaluate_policy", fake_evaluate_policy)

    config = {
        "training": {"total_timesteps": 2, "learning_rate": 0.1},
        "network": {"policy_type": "MlpPolicy"},
        "advanced": {"device": "cpu"},
        "callbacks": {"checkpoint": {"enabled": False}},
        "evaluation": {"enabled": True, "deterministic": True},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml_dump(config))

    env = DummyEnv()
    eval_env = DummyEnv()
    model, stats = trainer.train_rl_agent(
        env=env,
        algorithm="FAKE",
        config_path=str(cfg_path),
        save_path=str(tmp_path / "save"),
        eval_env=eval_env,
        eval_freq=1,
        n_eval_episodes=1,
        verbose=0,
        seed=0,
    )

    assert isinstance(model, FakeAlgo)
    assert model.learn_calls == [2]
    assert stats["mean_reward"] == 42.0
    assert stats["total_timesteps"] == 2


def yaml_dump(data):
    import yaml

    return yaml.safe_dump(data)
