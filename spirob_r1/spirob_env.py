import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
import pandas as pd
import os

class SpirobEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, xml_path="spirob_physics_model.xml", render_mode=None, max_steps=700):
        super().__init__()
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        self.render_mode = render_mode
        self.viewer = None
        self.max_steps = max_steps
        self.step_count = 0
        self.episode_count = 0
        self.success_count = 0 
        self.should_render = False

        self.tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
        self.target_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target")

        # --- LOAD & SORT TARGETS BY HEIGHT ---
        if os.path.exists("reachable_points.csv"):
            df = pd.read_csv("reachable_points.csv")
            # Start with targets that require less curling (lower Z)
            df = df.sort_values(by='z').reset_index(drop=True)
            self.target_list = df.values
            print(f"Env: Loaded {len(self.target_list)} points sorted by height.")
        else:
            self.target_list = np.array([[0.03, 0.0, 0.05]])

        # Start curriculum at 15% difficulty
        self.curriculum_percent = 0.15
        self._update_target_pool()
        self.current_target = self.target_pool[np.random.randint(len(self.target_pool))].copy()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)
        self.prev_dist = None

    def _update_target_pool(self):
        limit = int(len(self.target_list) * self.curriculum_percent)
        self.target_pool = self.target_list[:max(limit, 10)]

    def _get_obs(self):
        tip = self.data.site_xpos[self.tip_id].copy()
        target = self.data.site_xpos[self.target_id].copy()
        return np.concatenate([
            tip, target, target - tip, 
            self.data.ctrl.copy(), 
            self.data.qvel[:3] # Use joint velocities for better stability awareness
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode_count += 1
        self.should_render = (self.episode_count % 10 == 0)
        
        mujoco.mj_resetData(self.model, self.data)
        self.model.site_pos[self.target_id] = self.current_target
        
        mujoco.mj_forward(self.model, self.data)
        # Start with slightly higher tension for a stable neutral pose
        self.data.ctrl[:] = np.random.uniform(-5, -4.5, 3) 
        self.step_count = 0
        self.prev_dist = np.linalg.norm(self.data.site_xpos[self.tip_id] - self.data.site_xpos[self.target_id])
        
        return self._get_obs(), {}

    def step(self, action):
        # 1. Physics Step: Apply delta control and clip to motor limits
        self.data.ctrl[:] = np.clip(self.data.ctrl + action * 0.15, -5, 0)
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        tip_pos = self.data.site_xpos[self.tip_id].copy()
        target_pos = self.data.site_xpos[self.target_id].copy()
        dist = np.linalg.norm(tip_pos - target_pos)
        
        # 2. Reward & Success Thresholds
        # Start with 1cm precision; move to 5mm as curriculum advances
        threshold = 0.01 if self.curriculum_percent < 0.5 else 0.005
        terminated = bool(dist < threshold) 
        truncated = bool(self.step_count >= self.max_steps)
        
        # Dense reward system: Exponential pull + progress delta
        reward = np.exp(-20.0 * dist) + (self.prev_dist - dist) * 150.0
        self.prev_dist = dist
        
        # Stability penalty to reduce flailing
        reward -= 0.01 * np.linalg.norm(self.data.qvel)

        # 3. Success Handling & Target Persistence
        # Target coordinate remains fixed in reset() until changed here
        if terminated:
            reward += 200.0
            self.success_count += 1
            print(f"🎯 SUCCESS! Ep {self.episode_count} | Dist: {dist:.6f}")
            print(f"   Tip Pos:    {np.round(tip_pos, 4)}")
            print(f"   Target Pos: {np.round(target_pos, 4)}")
            
            # Advance curriculum every 30 successes
            if self.success_count % 30 == 0 and self.curriculum_percent < 1.0:
                self.curriculum_percent = min(1.0, self.curriculum_percent + 0.10)
                self._update_target_pool()
            
            # UPDATE TARGET ONLY ON SUCCESS
            self.current_target = self.target_pool[np.random.randint(len(self.target_pool))].copy()
            print(f"   Moving to New Target: {np.round(self.current_target, 4)}")

        # 4. Info Dict for TensorBoard Logging
        info = {
            "is_success": terminated,
            "episode_dist": dist,
            "curriculum_level": self.curriculum_percent
        }

        # 5. Periodic Status Logging (Failed/Truncated attempts)
        if (terminated or truncated) and self.episode_count % 10 == 0:
            status = "WIN" if terminated else "RETRY (Same Target)"
            print(f"\n--- Episode {self.episode_count} Summary ---")
            print(f"Target Pos: {np.round(target_pos, 4)}")
            print(f"Tip Pos:    {np.round(tip_pos, 4)}")
            print(f"Final Dist: {dist:.6f} | Status: {status}")
            print(f"Curriculum: {self.curriculum_percent*100:.0f}% height range")
            print("------------------------------\n")

        if self.should_render and self.render_mode == "human":
            self.render()

        # STRICTLY return 5 values to satisfy Monitor/Gymnasium API
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()