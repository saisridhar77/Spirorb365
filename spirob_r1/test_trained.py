from stable_baselines3 import PPO
from spirob_env import SpirobEnv
import mujoco.viewer

env = SpirobEnv()
model = PPO.load("ppo_spirob")

obs, _ = env.reset()

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, _ = env.step(action)
        viewer.sync()

        if done:
            obs, _ = env.reset()
