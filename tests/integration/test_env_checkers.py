import numpy as np
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check

from robonav.envs.navigation_env import NavigationEnv


def test_gymnasium_checker():
    gym_check(NavigationEnv())


def test_stable_baselines3_checker():
    sb3_check(NavigationEnv())


def test_random_driving_always_gives_valid_data():
    env = NavigationEnv()
    env.action_space.seed(0)
    for episode in range(20):
        obs, _ = env.reset(seed=episode)
        done = False
        while not done:
            assert env.observation_space.contains(obs)
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert np.isfinite(reward)
            done = terminated or truncated
        assert env.observation_space.contains(obs)