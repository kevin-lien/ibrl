"""Numpy version of env/robosuite_wrapper.PixelRobosuite (no torch).

Same semantics as the authors' wrapper:
  * render each camera at `image_size`, flip vertically, resize to `rl_image_size` with
    antialiased bicubic (bit-matched to torchvision, see resize.py)
  * proprio = [eef_pos(3), eef_quat(4), gripper_qpos(2)] stacked newest-first, zero padded
  * reward 1 on success, episode ends on success when end_on_success
Differences: images are HWC uint8 numpy (JAX/flax convention) instead of CHW torch tensors.
"""
from collections import defaultdict

import numpy as np

from jax_ibrl.resize import resize_uint8_hwc

PROP_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
PROP_DIM = 9
# env/robosuite_wrapper.STATE_KEYS (dataset key "object" == env key "object-state")
STATE_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
STATE_DIM = {"Lift": 19, "PickPlaceCan": 23, "NutAssemblySquare": 23}


def concat_obs(curr_idx: int, obses: list, obs_stack: int) -> np.ndarray:
    """[obs[t], obs[t-1], ..., obs[t-stack+1]] concatenated on axis 0, zeros before episode start."""
    vals = []
    for offset in range(obs_stack):
        if curr_idx - offset >= 0:
            vals.append(np.asarray(obses[curr_idx - offset]))
        else:
            vals.append(np.zeros_like(vals[-1]))
    return np.concatenate(vals, axis=0)


class NumpyRobosuite:
    def __init__(
        self,
        env_name: str,
        robots,
        episode_length: int,
        *,
        image_size: int = 224,
        rl_image_size: int = 96,
        rl_cameras=("agentview",),
        prop_stack: int = 1,
        end_on_success: bool = True,
        env_reward_scale: float = 1.0,
        reward_shaping: bool = False,
        use_state: bool = False,
        state_stack: int = 1,
    ):
        # import here so that importing this module stays cheap
        import robosuite
        from robosuite import load_controller_config

        self.ctrl_config = load_controller_config(default_controller="OSC_POSE")
        self.ctrl_config["control_delta"] = True
        self.use_state = use_state
        self.state_stack = state_stack
        # state mode: no camera at all -> no renderer / EGL context (the torch wrapper still
        # creates an offscreen renderer with an empty camera list; observations are identical)
        self.rl_cameras = [] if use_state else list(rl_cameras)
        cam_kwargs = dict(has_offscreen_renderer=False, use_camera_obs=False) if use_state else dict(
            has_offscreen_renderer=True, use_camera_obs=True, camera_names=self.rl_cameras,
            camera_heights=image_size, camera_widths=image_size)
        self.env = robosuite.make(
            env_name=env_name,
            robots=list(robots),
            controller_configs=self.ctrl_config,
            reward_shaping=reward_shaping,
            horizon=episode_length,
            **cam_kwargs,
        )
        self.image_size = image_size
        self.rl_image_size = rl_image_size
        self.prop_stack = prop_stack
        self.end_on_success = end_on_success
        self.env_reward_scale = env_reward_scale
        self.action_dim = len(self.env.action_spec[0])
        self.prop_shape = (PROP_DIM * prop_stack,)
        self.image_shape = (rl_image_size, rl_image_size, 3)
        self.state_shape = (STATE_DIM[env_name] * state_stack,) if use_state else None
        self._past_state: list = []

        self.time_step = 0
        self.episode_reward = 0.0
        self.terminal = True
        self._past_prop: list = []

    def _extract(self, obs) -> dict:
        prop = np.concatenate([obs[k] for k in PROP_KEYS]).astype(np.float32)
        self._past_prop.append(prop)
        rl_obs = {"prop": concat_obs(len(self._past_prop) - 1, self._past_prop, self.prop_stack)}
        if self.use_state:
            state = np.concatenate(
                [obs["object-state" if k == "object" else k] for k in STATE_KEYS]).astype(np.float32)
            self._past_state.append(state)
            return {"state": concat_obs(len(self._past_state) - 1, self._past_state, self.state_stack)}
        for cam in self.rl_cameras:
            img = obs[f"{cam}_image"][::-1]
            if self.rl_image_size != self.image_size:
                img = resize_uint8_hwc(img, self.rl_image_size)
            rl_obs[cam] = np.ascontiguousarray(img, dtype=np.uint8)
        return rl_obs

    def reset(self) -> dict:
        self.time_step = 0
        self.episode_reward = 0.0
        self.terminal = False
        self._past_prop = []
        self._past_state = []
        return self._extract(self.env.reset())

    def step(self, action: np.ndarray):
        """returns obs, reward, terminal, success"""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        self.time_step += 1
        obs, reward, terminal, _ = self.env.step(action)
        rl_obs = self._extract(obs)
        self.episode_reward += reward
        success = reward == 1
        if success and self.end_on_success:
            terminal = True
        self.terminal = bool(terminal)
        return rl_obs, float(reward) * self.env_reward_scale, bool(terminal), bool(success)

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass
