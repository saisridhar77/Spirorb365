import os
import glob
import re
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from spirob_env import SpirobEnv

# --- CONFIG ---
CHECKPOINT_DIR = "checkpoints"
LOG_DIR = "tensorboard_logs"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TIMESTEPS_PER_CHUNK = 200_000
TOTAL_CHUNKS = 50 
DEVICE = "cpu"

# --- TENSORBOARD CALLBACK ---
class TensorboardCallback(BaseCallback):
    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        self.logger.record('rollout/step_distance', info.get('episode_dist'))
        self.logger.record('rollout/curriculum_level', info.get('curriculum_level'))
        return True

def make_env():
    # Wrap with Monitor to track success_rate and ep_rew_mean automatically
    env = SpirobEnv(render_mode="human")
    return Monitor(env)

# Initialize VecEnv
env = DummyVecEnv([make_env])

# --- LOAD OR CREATE ---
models = glob.glob(f"{CHECKPOINT_DIR}/spirob_*.zip")
start_chunk = 0

if models:
    # Use numerical sort to avoid Chunk 14 vs Chunk 9 confusion
    models.sort(key=lambda f: int(re.search(r'spirob_(\d+)', f).group(1)))
    latest = models[-1]
    
    m = re.search(r"spirob_(\d+)", latest)
    if m:
        start_chunk = int(m.group(1)) + 1
    
    stats_path = f"{CHECKPOINT_DIR}/vecnorm_{start_chunk-1}.pkl"
    if os.path.exists(stats_path):
        env = VecNormalize.load(stats_path, env)
        print(f"Loaded VecNormalize stats: {stats_path}")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True)
    
    print(f"✅ Loading LATEST checkpoint: {latest}")
    model = PPO.load(latest, env=env, device=DEVICE, tensorboard_log=LOG_DIR)


else:
    print("Starting fresh training...")
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=5e-4,
        n_steps=4096,     # Larger buffer for continuum robot complexity
        batch_size=512,
        n_epochs=15,      # More passes over data to improve stability
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,   # Maintain exploration to avoid spiral local minima
        verbose=1,
        device=DEVICE,
        tensorboard_log=LOG_DIR,
    )

# --- TRAINING LOOP ---
try:
    for i in range(start_chunk, start_chunk + TOTAL_CHUNKS):
        print(f"\n===== STARTING CHUNK {i} =====")
        
        model.learn(
            total_timesteps=TIMESTEPS_PER_CHUNK,
            reset_num_timesteps=False,
            callback=TensorboardCallback(),
            tb_log_name="PPO_Spirob_Training"
        )

        # Save Checkpoint
        model.save(f"{CHECKPOINT_DIR}/spirob_{i}")
        env.save(f"{CHECKPOINT_DIR}/vecnorm_{i}.pkl")
        print(f"Successfully saved chunk {i}")

except KeyboardInterrupt:
    print("\nTraining manually stopped.")

model.save("ppo_spirob_final")
env.save("vecnorm_final.pkl")
print("Final model saved.")