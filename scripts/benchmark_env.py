"""How many simulation steps per second can we run?"""
import time

from robonav.envs.navigation_env import NavigationEnv

STEPS = 20_000

env = NavigationEnv()
env.action_space.seed(0)
env.reset(seed=0)

episodes = 0
start = time.perf_counter()
for _ in range(STEPS):
    _, _, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        env.reset()
        episodes += 1
elapsed = time.perf_counter() - start

speed = STEPS / elapsed
print(f"{speed:,.0f} steps/s over {episodes} finished episodes")
print(f"1 million steps would take {1_000_000 / speed / 60:.1f} minutes")