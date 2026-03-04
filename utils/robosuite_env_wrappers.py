import numpy as np
import robosuite


class RobosuiteStateOnlyEnvWrapper:
    """Lightweight state-only wrapper used for hpga-dp training and eval."""

    def __init__(self, config, headless=True):
        self.headless = headless

        env_kwargs = dict(config.get("env_kwargs", {}))
        env_kwargs["render_camera"] = "agentview"
        env_kwargs["has_offscreen_renderer"] = True
        env_kwargs["ignore_done"] = False
        env_kwargs["use_object_obs"] = True
        env_kwargs["use_camera_obs"] = True
        env_kwargs["camera_heights"] = 800
        env_kwargs["camera_widths"] = 800
        env_kwargs["camera_depths"] = True
        env_kwargs["robots"] = "Panda"

        if not self.headless:
            env_kwargs["has_renderer"] = True

        self.env_name = config["env_name"]
        self.env = robosuite.make(env_name=self.env_name, **env_kwargs)

        obs = self.env.reset()
        self.curr_rendered_obs = obs["agentview_image"][::-1].copy()
        depth = obs["agentview_depth"][::-1]
        if depth.ndim == 2:
            depth = depth[..., None]
        self.curr_depth = self._to_real_depth(depth)

    def _process_object_state(self, object_state):
        if self.env_name in {"Coffee_D0", "MugCleanup_D0", "Threading_D0"}:
            coffee_pod_pos = object_state[0:3]
            coffee_pod_quat_xyzw = object_state[3:7]
            coffee_pod_quat = np.array(
                [coffee_pod_quat_xyzw[3], coffee_pod_quat_xyzw[0], coffee_pod_quat_xyzw[1], coffee_pod_quat_xyzw[2]]
            )
            coffee_machine_pos = object_state[14:17]
            coffee_machine_quat_xyzw = object_state[7:11]
            coffee_machine_quat = np.array(
                [coffee_machine_quat_xyzw[3], coffee_machine_quat_xyzw[0], coffee_machine_quat_xyzw[1], coffee_machine_quat_xyzw[2]]
            )
            return np.concatenate([coffee_pod_pos, coffee_pod_quat, coffee_machine_pos, coffee_machine_quat])

        if self.env_name == "Stack_D0":
            cube_a_pos = object_state[0:3]
            cube_a_quat_xyzw = object_state[3:7]
            cube_a_quat = np.array([cube_a_quat_xyzw[3], cube_a_quat_xyzw[0], cube_a_quat_xyzw[1], cube_a_quat_xyzw[2]])
            cube_b_pos = object_state[7:10]
            cube_b_quat_xyzw = object_state[10:14]
            cube_b_quat = np.array([cube_b_quat_xyzw[3], cube_b_quat_xyzw[0], cube_b_quat_xyzw[1], cube_b_quat_xyzw[2]])
            return np.concatenate([cube_a_pos, cube_a_quat, cube_b_pos, cube_b_quat])

        if self.env_name == "Square_D0":
            needed = object_state[7:].copy()
            quat = np.zeros(4)
            quat[0] = needed[6]
            quat[1] = needed[3]
            quat[2] = needed[4]
            quat[3] = needed[5]
            needed[3:7] = quat
            return needed

        return object_state

    def reset(self, seed=None, options=None):
        obs = self.env.reset()
        self.curr_rendered_obs = obs["agentview_image"][::-1].copy()

        depth = obs["agentview_depth"][::-1]
        if depth.ndim == 2:
            depth = depth[..., None]
        self.curr_depth = self._to_real_depth(depth)

        obs["object-state"] = self._process_object_state(obs["object-state"])
        state = np.concatenate(
            [
                obs["robot0_eef_pos"],
                obs["robot0_eef_quat"],
                obs["robot0_gripper_qpos"],
                obs["robot0_gripper_qvel"],
                obs["object-state"],
            ]
        )
        return {"state": state}, {}

    def step(self, action):
        obs, reward, terminated, info = self.env.step(action)
        self.curr_rendered_obs = obs["agentview_image"][::-1].copy()

        depth = obs["agentview_depth"][::-1]
        if depth.ndim == 2:
            depth = depth[..., None]
        self.curr_depth = self._to_real_depth(depth)

        obs["object-state"] = self._process_object_state(obs["object-state"])
        state = np.concatenate(
            [
                obs["robot0_eef_pos"],
                obs["robot0_eef_quat"],
                obs["robot0_gripper_qpos"],
                obs["robot0_gripper_qvel"],
                obs["object-state"],
            ]
        )
        return {"state": state}, reward, terminated, False, info

    def get_rendered_img(self):
        return None if self.curr_rendered_obs is None else self.curr_rendered_obs.copy()

    def get_depth_img(self):
        return None if self.curr_depth is None else self.curr_depth.copy()

    def render(self):
        self.env.render()

    def is_success(self):
        succ = self.env._check_success()
        if isinstance(succ, dict):
            return succ
        return {"task": succ}

    def close(self):
        self.env.close()

    def _to_real_depth(self, depth_map):
        assert np.all(depth_map >= 0.0) and np.all(depth_map <= 1.0)
        extent = self.env.sim.model.stat.extent
        far = self.env.sim.model.vis.map.zfar * extent
        near = self.env.sim.model.vis.map.znear * extent
        return near / (1.0 - depth_map * (1.0 - near / far))