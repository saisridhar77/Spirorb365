import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from spirob_env import SpirobEnv

env = SpirobEnv()


obs, _ = env.reset()

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:

    while viewer.is_running():

        action, _ = model.predict(obs, deterministic=True)

        obs, reward, done, _, info = env.step(action)

        print(f"dist: {info['dist']:.4f}")

        viewer.sync()

        if done:
            obs, _ = env.reset()
