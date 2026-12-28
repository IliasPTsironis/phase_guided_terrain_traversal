from typing import Any, Dict, Optional, Union
import functools

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import collision
from mujoco_playground._src import mjx_env
import robots.base as robot_base
import robots.gait as gait
from robots.heightmap import create_sensor_matrix as _create_sensor_matrix
from robots.heightmap import raycast_sensor as _raycast_sensor


class Joystick_Base(robot_base.RobotEnv):
  """Track a joystick command."""

  def __init__(
      self,
      consts,
      task: str = "flat_terrain",
      config: config_dict.ConfigDict = None,
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    if config is None:
      config = consts.default_config()
    super().__init__(
        consts=consts,
        xml_path=consts.task_to_xml(task).as_posix(),
        config=config,
        config_overrides=config_overrides,
    )
    # Bind robot-specific heightmap parameters
    self._heightmap_fn = functools.partial(
        _create_sensor_matrix,
        dist_x=consts.dist_x,
        dist_y=consts.dist_y,
        num_heightscans=consts.num_heightscans,
        num_widthscans=consts.num_widthscans,
    )

  def reset(self, rng: jax.Array) -> mjx_env.State:
    qpos = self._init_q
    qvel = jp.zeros(self.mjx_model.nv)

    # x=+U(-0.5, 0.5), y=+U(-0.5, 0.5), yaw=U(-3.14, 3.14).
    rng, key = jax.random.split(rng)
    dxy = jax.random.uniform(key, (2,), minval=-0.5, maxval=0.5)
    qpos = qpos.at[0:2].set(qpos[0:2] + dxy)
    rng, key = jax.random.split(rng)
    yaw = jax.random.uniform(key, (1,), minval=-3.14, maxval=3.14)

    quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
    new_quat = math.quat_mul(qpos[3:7], quat)
    qpos = qpos.at[3:7].set(new_quat)

    # d(xyzrpy)=U(-0.5, 0.5)
    rng, key = jax.random.split(rng)
    qvel = qvel.at[0:6].set(
        jax.random.uniform(key, (6,), minval=-0.1, maxval=0.1)
    )

    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])
    data = mjx.forward(self.mjx_model, data)

    #Use this if some envs start from stairs or level 1
    heightscan=self._heightmap_fn(self.mjx_model,data,data.qpos[:3],0)
    qpos = qpos.at[2].set(qpos[2] +jp.max(heightscan[...,2]))
    data = data.replace(qpos=qpos)
    data = mjx.forward(self.mjx_model, data)

    rng, key1, key2, key3 = jax.random.split(rng, 4)
    time_until_next_pert = jax.random.uniform(
        key1,
        minval=self._config.pert_config.kick_wait_times[0],
        maxval=self._config.pert_config.kick_wait_times[1],
    )
    steps_until_next_pert = jp.round(time_until_next_pert / self.dt).astype(
        jp.int32
    )
    pert_duration_seconds = jax.random.uniform(
        key2,
        minval=self._config.pert_config.kick_durations[0],
        maxval=self._config.pert_config.kick_durations[1],
    )
    pert_duration_steps = jp.round(pert_duration_seconds / self.dt).astype(
        jp.int32
    )
    pert_mag = jax.random.uniform(
        key3,
        minval=self._config.pert_config.velocity_kick[0],
        maxval=self._config.pert_config.velocity_kick[1],
    )

    rng, key1, key2 = jax.random.split(rng, 3)
    time_until_next_cmd = jax.random.exponential(key1) * 5.0

    steps_until_next_cmd = jp.round(time_until_next_cmd / self.dt).astype(
        jp.int32
    )

    cmd = jax.random.uniform(
        key2, shape=(3,), minval=self._cmd_u_min, maxval=self._cmd_u_max
    )
    rng, key = jax.random.split(rng)

    gait_freq = jax.random.uniform(
        key,  minval=self._config.gait_freq[0], maxval=self._config.gait_freq[1]
    )
    qpos_error_history = jp.zeros(self._config.history_len * 12)
    qvel_history = jp.zeros(self._config.history_len * 12)
    heightscan=self._heightmap_fn(self.mjx_model,data,data.qpos[:3],0)
    info = {
        "rng": rng,
        "command": cmd,
        "step":0,
        "steps_until_next_cmd": steps_until_next_cmd,
        "phase":gait.PHASES,
        "phase_dt":2*jp.pi*self.dt*gait_freq,
        "gait_freq":gait_freq,
        "last_act": jp.zeros(self.mjx_model.nu),
        "last_last_act": jp.zeros(self.mjx_model.nu),
        "feet_air_time": jp.zeros(4),
        "last_contact": jp.zeros(4, dtype=bool),
        "swing_peak": jp.zeros(4),
        "H_max":0.1*jp.ones(4),
        "heightscan":heightscan,
        "H_min":0.*jp.ones(4),
        "stance_offset":jp.zeros(4),
        # ground height under each foot at its last stance (freeze_stance_ref)
        "ground_ref":self._feet_ground(data),
        # sim2real (level_real): per-episode action delay and heightmap lag/offset
        **self._sim2real_sample(rng),
        "obs_heightscan":heightscan,
        "motor_targets":0.*jp.ones(12),
        "qpos_error_history": qpos_error_history,
        "qvel_history": qvel_history,
        "steps_until_next_pert": steps_until_next_pert,
        "pert_duration_seconds": pert_duration_seconds,
        "pert_duration": pert_duration_steps,
        "steps_since_last_pert": 0,
        "pert_steps": 0,
        "pert_dir": jp.zeros(3),
        "pert_mag": pert_mag,
        "perturbation_type": self._config.pert_config.type,
    }

    metrics = {}
    for k in self._config.reward_config.scales.keys():
      metrics[f"reward/{k}"] = jp.zeros(())
    metrics["swing_peak"] = jp.zeros(())
    metrics["tilt_deg"] = jp.zeros(())
    metrics["over_10deg"] = jp.zeros(())
    metrics["body_clearance"] = jp.zeros(())

    obs = self._get_obs(data, info)
    reward, done = jp.zeros(2)
    self._weights=np.array([1.0,0.,0.]*4)
    self.init_feet_pos.at[:].set(self.get_feet_pos(data))
    return mjx_env.State(data, obs, reward, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:

    if self._config.pert_config.enable:
      state = self._maybe_apply_perturbation(state)
    s2r = self._config.get("sim2real", None)
    applied = action
    if s2r is not None:
      # One control step (20 ms) of extra latency in some episodes, as on the
      # real robot (DDS + LiDAR pipeline).
      applied = jp.where(state.info["act_delay"], state.info["last_act"], action)
    motor_targets = self._default_pose + applied * self._config.action_scale
    data = mjx_env.step(
        self.mjx_model, state.data, motor_targets, self.n_substeps
    )
    state.info["motor_targets"] = motor_targets

    contact = self.compute_contact(data, self._feet_geom_id, self._floor_geom_id)

    contact_filt = contact | state.info["last_contact"]
    first_contact = (state.info["feet_air_time"] > 0.0) * contact_filt
    state.info["feet_air_time"] += self.dt
    p_f = self.get_feet_pos(data)
    p_fz = p_f[..., -1]
    state.info["swing_peak"] = jp.maximum(state.info["swing_peak"], p_fz)

    heightscan=self._heightmap_fn(self.mjx_model,data,data.qpos[:3],self.get_yaw(data))
    n = (heightscan.shape[0] - 1) // 2
    top_right = heightscan[:n, n+1:,2]
    top_left = heightscan[:n, :n,2]
    back_right = heightscan[n+1:, n+1:,2]
    back_left = heightscan[n+1:, :n,2]

    H_max_value = jp.array([
      jp.max(top_right),
      jp.max(top_left),
      jp.max(back_right),
      jp.max(back_left)
    ])
    H_min_value = jp.array([
      jp.min(top_right),
      jp.min(top_left),
      jp.min(back_right),
      jp.min(back_left)
    ])
    state.info["heightscan"]=heightscan
    state.info["obs_heightscan"]=heightscan
    if s2r is not None:
      # What the policy SEES is the heightmap of the real robot: built from
      # LiDAR scans that are up to ~0.15 s old (the robot has moved on since)
      # and from a localisation with a few cm of error. The rewards keep using
      # the true heightscan above.
      pos = data.qpos[:3]
      lagged = pos.at[:2].add(-state.info["hm_lag"] * self.get_global_linvel(data)[:2]
                              + state.info["hm_xy"])
      state.info["obs_heightscan"] = self._heightmap_fn(
          self.mjx_model, data, lagged, self.get_yaw(data))
    state.info["H_max"]=H_max_value-H_min_value
    state.info["H_min"]=H_min_value
    state.info["stance_offset"], state.info["ground_ref"] = self._stance_offset(data, state.info)

    obs = self._get_obs(data, state.info)
    # Guard against a numerically exploded simulation (seen with the full
    # collision model): end that episode and keep NaN/inf out of the
    # observations, otherwise one env poisons the whole PPO update.
    obs = jax.tree.map(lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), obs)

    done = self._get_termination(data)

    rewards = self._get_reward(
        data, action, state.info, state.metrics, done, first_contact, contact
    )
    rewards = {
        k: v * self._config.reward_config.scales[k]
        for k, v in rewards.items()
        if k in self._config.reward_config.scales
    }
    reward = jp.nan_to_num(jp.clip(sum(rewards.values()) * self.dt, 0.0, 10000.0))
    # level_safe: an explicit fall penalty OUTSIDE the clip at 0 above. Inside
    # it a fall costs at most the step's own small reward; with discount 0.97
    # (horizon ~0.7 s) the lost future reward alone is a weak deterrent.
    reward = reward - self._config.reward_config.get("fall_penalty", 0.0) * done

    state.info["last_last_act"] = state.info["last_act"]
    state.info["last_act"] = action
    state.info["step"] += 1
    phase_unwrapped=state.info["phase"]+state.info["phase_dt"]
    state.info["phase"]=jp.fmod(phase_unwrapped,2*jp.pi)
    state.info["steps_until_next_cmd"] -= 1
    state.info["rng"], key1, key2 = jax.random.split(state.info["rng"], 3)
    state.info["command"] = jp.where(
        state.info["steps_until_next_cmd"] <= 0,
        self.sample_command(key1, state.info["command"]),
        state.info["command"],
    )
    state.info["steps_until_next_cmd"] = jp.where(
        done | (state.info["steps_until_next_cmd"] <= 0),
        jp.round(jax.random.exponential(key2) * 5.0 / self.dt).astype(jp.int32),
        state.info["steps_until_next_cmd"],
    )
    state.info["feet_air_time"] *= ~contact
    state.info["last_contact"] = contact
    state.info["swing_peak"] *= ~contact
    for k, v in rewards.items():
      state.metrics[f"reward/{k}"] = v
    state.metrics["swing_peak"] = jp.mean(state.info["swing_peak"])
    state.metrics["tilt_deg"] = self._tilt_deg(data)
    state.metrics["over_10deg"] = (self._tilt_deg(data) > 10.0).astype(jp.float32)
    state.metrics["body_clearance"] = self._body_clearance(data, state.info)

    done = done.astype(reward.dtype)
    state = state.replace(data=data, obs=obs, reward=reward, done=done)
    return state

  def _get_termination(self, data: mjx.Data) -> jax.Array:
    fall_termination = self.get_upvector(data)[-1] < 0.0
    # level_safe: end the episode as soon as the robot is clearly falling
    # (tilt above fall_tilt_deg) instead of only when upside down, so that the
    # fall penalty is tied to the moments that led to it.
    fall_tilt = self._config.reward_config.get("fall_tilt_deg", 0.0)
    if fall_tilt > 0:
      fall_termination = fall_termination | (self._tilt_deg(data) > fall_tilt)
    exploded = (jp.any(~jp.isfinite(data.qpos)) | jp.any(~jp.isfinite(data.qvel))
                | (jp.max(jp.abs(data.qvel)) > 1e3))
    return fall_termination | exploded

  def _get_obs(
      self, data: mjx.Data, info: dict[str, Any]
  ) -> Dict[str, jax.Array]:
    gyro = self.get_gyro(data)
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_gyro = (
        gyro
        + (2 * jax.random.uniform(noise_rng, shape=gyro.shape) - 1)
        * self._config.noise_config.level
        * self._config.noise_config.scales.gyro
    )

    gravity = self.get_gravity(data)
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_gravity = (
        gravity
        + (2 * jax.random.uniform(noise_rng, shape=gravity.shape) - 1)
        * self._config.noise_config.level
        * self._config.noise_config.scales.gravity
    )

    joint_angles = data.qpos[7:]
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_joint_angles = (
        joint_angles
        + (2 * jax.random.uniform(noise_rng, shape=joint_angles.shape) - 1)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_pos
    )

    joint_vel = data.qvel[6:]
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_joint_vel = (
        joint_vel
        + (2 * jax.random.uniform(noise_rng, shape=joint_vel.shape) - 1)
        * self._config.noise_config.level
        * self._config.noise_config.scales.joint_vel
    )

    linvel = self.get_local_linvel(data)
    info["rng"], noise_rng = jax.random.split(info["rng"])
    noisy_linvel = (
        linvel
        + (2 * jax.random.uniform(noise_rng, shape=linvel.shape) - 1)
        * self._config.noise_config.level
        * self._config.noise_config.scales.linvel
    )

    cos = jp.cos(info["phase"])
    sin = jp.sin(info["phase"])
    phase = jp.concatenate([cos, sin])

    z_values = info.get("obs_heightscan", info["heightscan"])[..., 2].ravel()

    mean = jp.mean(z_values)
    std = jp.std(z_values)
    z_normal=(z_values-jp.min(z_values))*info.get("hm_scale", 1.0)   # as record_go2/deploy_real --hm-scale
    noisy_heightscan = (
      z_normal
      + (2 * jax.random.uniform(noise_rng, z_normal.shape) - 1)
      * self._config.noise_config.level
      * self._config.noise_config.scales.heightscan
    )

    should_update = (info["step"] % self._config.history_update_steps) == 0

    qvel_history = jp.where(
        should_update,
        jp.roll(info["qvel_history"], 12).at[:12].set(data.qvel[6:]),
        info["qvel_history"],
    )

    qpos_error_history = jp.where(
        should_update,
        jp.roll(info["qpos_error_history"], 12).at[:12].set(data.qpos[7:] - info["motor_targets"]),
        info["qpos_error_history"],
    )

    info["qvel_history"] = qvel_history
    info["qpos_error_history"] = qpos_error_history

    state = jp.hstack([
        noisy_gyro,  # 3
        noisy_gravity,  # 3
        noisy_joint_angles - self._default_pose,  # 12
        noisy_joint_vel,  # 12
        phase,# 8
        noisy_heightscan, #N^2
        info["gait_freq"],# 1
        info["last_act"],  # 12
        info["command"],  # 3
    ])

    accelerometer = self.get_accelerometer(data)
    angvel = self.get_global_angvel(data)
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr].ravel()

    if self._config.get("critic_clean", False):
      # Critic with the true values (level_robust_cc, 28/12/2026): no sensor
      # noise and the TRUE heightmap (no LiDAR lag / offset / scale / noise),
      # same layout and size as `state`, so a checkpoint of level_robust
      # continues without change. The actor (`state`) is untouched.
      z_true = info["heightscan"][..., 2].ravel()
      critic_state = jp.hstack([
          gyro, gravity, joint_angles - self._default_pose, joint_vel, phase,
          z_true - jp.min(z_true), info["gait_freq"], info["last_act"], info["command"],
      ])
    else:
      critic_state = state
    privileged_state = jp.hstack([
        critic_state,
        linvel,
    ])

    return {
        "state": state,
        "privileged_state": privileged_state,
    }

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      metrics: dict[str, Any],
      done: jax.Array,
      first_contact: jax.Array,
      contact: jax.Array,
  ) -> dict[str, jax.Array]:
    del metrics  # Unused.
    return {
        "tracking_lin_vel": self._reward_tracking_lin_vel(
            info["command"], self.get_local_linvel(data)
        ),
        "tracking_ang_vel": self._reward_tracking_ang_vel(
            info["command"], self.get_gyro(data)
        ),
        "lin_vel_z": self._cost_lin_vel_z(self.get_global_linvel(data)),
        "ang_vel_xy": self._cost_ang_vel_xy(self.get_global_angvel(data)),
        "orientation": self._cost_orientation(self.get_upvector(data)),
        "stand_still": self._cost_stand_still(info["command"], data.qpos[7:]),
        "termination": self._cost_termination(done),
        "pose": self._reward_pose(data.qpos[7:]),
        "torques": self._cost_torques(data.actuator_force),
        "action_rate": self._cost_action_rate(
            action, info["last_act"], info["last_last_act"]
        ),
        "energy": self._cost_energy(data.qvel[6:], data.actuator_force),
        "feet_slip": self._cost_feet_slip(data, contact, info),
        "feet_clearance": self._cost_feet_clearance(data,info["H_max"]),

        "feet_phase":self._reward_feet_phase(
            data, info["phase"],self._swing_target(info),self._stance_target(info)
        ),
        "level":self._reward_level(self.get_upvector(data))
            * self._level_track_gate(info["command"], self.get_local_linvel(data)),
        "tilt_limit":self._cost_tilt_limit(data),
        "body_low":self._cost_body_low(data, info),
        "body_height":self._reward_body_height(
            data,info
        ),
        "feet_swing":self._reward_swing(
            data, info["phase"], self._config.reward_config.swing_height,info["H_max"]
        ),
        "feet_air_time": self._reward_feet_air_time(
            info["feet_air_time"], first_contact, info["command"]
        ),
        "dof_pos_limits": self._cost_joint_pos_limits(data.qpos[7:]),
        "contact":self._reward_contact(info["phase"],contact),
        "center":self._reward_center(data,self.init_feet_pos),
        "feet_height":self._cost_feet_height(info["swing_peak"], first_contact, info)
    }
  # ---- Level-back extension (horizontal body for drone landing) ----

  def _level_body(self) -> bool:
    return bool(self._config.get("level_body", False))

  def _sim2real_sample(self, rng: jax.Array) -> dict:
    """Per-episode sim2real values (level_real); zeros when not configured."""
    s2r = self._config.get("sim2real", None)
    if s2r is None:
      return {"act_delay": jp.array(False), "hm_lag": jp.array(0.0), "hm_xy": jp.zeros(2),
              "hm_scale": jp.array(1.0)}
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.fold_in(rng, 7), 5)
    # level_robust: in some episodes a perfect map (no lag, no offset), so that
    # the simulator's own map is not "out of distribution" for the policy; and
    # a per-episode scale of the step heights (LiDAR that under/over-estimates
    # steps). level_real leaves both off (clean_prob 0, scale 1).
    clean = jax.random.uniform(k4) < s2r.get("clean_prob", 0.0)
    return {
        "act_delay": jax.random.uniform(k1) < s2r.act_delay_prob,
        "hm_lag": jp.where(clean, 0.0, jax.random.uniform(k2, minval=0.0, maxval=s2r.hm_lag_max)),
        "hm_xy": jp.where(clean, 0.0, jax.random.uniform(k3, (2,), minval=-s2r.hm_xy_noise, maxval=s2r.hm_xy_noise)),
        "hm_scale": jax.random.uniform(k5, minval=s2r.get("hm_scale_min", 1.0), maxval=s2r.get("hm_scale_max", 1.0)),
    }

  def _feet_ground(self, data: mjx.Data) -> jax.Array:
    """Ground height (world z) right under each foot (zeros without level_body)."""
    if not self._level_body():
      return jp.zeros(4)
    feet_xy = data.site_xpos[self._feet_site_id][:, :2]
    ray_z = jp.full((4, 1), data.qpos[2] + 0.6)
    origins = jp.concatenate([feet_xy, ray_z], axis=-1)
    hits = jax.vmap(_raycast_sensor, in_axes=(None, None, 0))(
        self.mjx_model, data, origins
    )
    return hits[:, 2]

  def _stance_offset(self, data: mjx.Data, info: dict[str, Any]):
    """Per-leg stance offset (m): ground height under each foot minus the mean.

    Positive for a foot standing on higher ground. With a horizontal body that
    foot must be closer to the body, so its stance target is raised by this
    amount. Returns (offset, ground_ref); zeros when level_body is off
    (original PGTT behaviour).

    freeze_stance_ref (01/12/2026): without it the ground is read under every
    foot at every step, so when a SWINGING foot passes over a step edge the
    mean jumps by ~1/4 of the step and the targets of the three STANCE feet
    jump with it, although nothing changed under them. With it:
      - the mean uses, for each foot, the ground at its last stance
        (frozen while the foot swings, updated when it is in stance again);
      - a stance foot or a foot in the first half of its swing (lifting off)
        keeps the level it stands / stood on;
      - a foot in the second half of its swing (coming down) aims at the
        ground under it now, i.e. where it is about to land.
    So the stance targets only change when the support really changes.
    """
    ground_ref = info["ground_ref"]
    if not self._level_body():
      return jp.zeros(4), ground_ref
    ground = self._feet_ground(data)
    lim = self._config.reward_config.max_stance_offset
    # stance_offset_scale < 1 (level_band): the stance targets ask for a back
    # that follows the terrain by (1 - scale), e.g. 0.7 -> ~4 deg on a 10 cm
    # step under the 0.39 m wheelbase (fully terrain-following: ~14.5 deg).
    k = self._config.reward_config.get("stance_offset_scale", 1.0)
    if not self._config.reward_config.get("freeze_stance_ref", False):
      return jp.clip(k * (ground - jp.mean(ground)), -lim, lim), ground
    phase = info["phase"]
    stance = phase < 2 * jp.pi * gait.p_stance
    landing = phase >= jp.pi * (1 + gait.p_stance)   # second half of the swing
    ground_ref = jp.where(stance, ground, ground_ref)
    target = jp.where(landing, ground, ground_ref)
    return jp.clip(k * (target - jp.mean(ground_ref)), -lim, lim), ground_ref

  def _stance_target(self, info: dict[str, Any]) -> jax.Array:
    # Desired foot z in the body frame during stance, one value per leg.
    return self._config.reward_config.base_feet_distance + info["stance_offset"]

  def _swing_target(self, info: dict[str, Any]) -> jax.Array:
    # Desired foot z in the body frame at the top of the swing, per leg.
    cfg = self._config.reward_config
    lift = cfg.swing_height - cfg.base_feet_distance  # 0.1 m for the Go2
    peak = self._stance_target(info) + lift + info["H_max"]
    if self._level_body():
      peak = jp.minimum(peak, cfg.max_swing_z)
    return peak

  def _reward_level(self, torso_zaxis: jax.Array) -> jax.Array:
    # 1 when the back is horizontal, decays with sin^2(tilt).
    # level_band_deg (level_band): full reward anywhere inside +-band, decay
    # only for the tilt beyond it (the drone needs < 10 deg, not 0 deg).
    tilt_sq = jp.sum(jp.square(torso_zaxis[:2]))
    band = jp.sin(jp.deg2rad(self._config.reward_config.get("level_band_deg", 0.0))) ** 2
    excess = jp.maximum(tilt_sq - band, 0.0)
    return jp.exp(-excess / self._config.reward_config.get("level_sigma", 0.01))

  def _level_track_gate(self, command: jax.Array, local_vel: jax.Array) -> jax.Array:
    # 1 when the xy command is tracked, -> 0 when the robot ignores it.
    sigma = self._config.reward_config.get("level_track_sigma", 0.1)
    err = jp.sum(jp.square(command[:2] - local_vel[:2]))
    return jp.exp(-err / sigma)

  def _cost_tilt_limit(self, data: mjx.Data) -> jax.Array:
    # 0 below tilt_limit_deg, grows fast above it (rad^2).
    lim = jp.deg2rad(self._config.reward_config.get("tilt_limit_deg", 6.0))
    tilt = jp.deg2rad(self._tilt_deg(data))
    return jp.square(jp.maximum(0.0, tilt - lim))

  def _body_clearance(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
    # Height of the trunk above the ground right under it (mean of the
    # 3x3 heightscan points around the centre).
    hs = info["heightscan"][..., 2]
    i, j = hs.shape[0] // 2, hs.shape[1] // 2
    return data.qpos[2] - jp.mean(hs[i - 1:i + 2, j - 1:j + 2])

  def _cost_body_low(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
    # With the full collision model the level policy learned to "crawl" with
    # the belly and thighs almost on the step (trunk ~10 cm above it instead
    # of ~27 cm) and got stuck. 0 above min_body_height, grows below it (m^2).
    h_min = self._config.reward_config.get("min_body_height", 0.22)
    return jp.square(jp.maximum(0.0, h_min - self._body_clearance(data, info)))

  def _tilt_deg(self, data: mjx.Data) -> jax.Array:
    up_z = jp.clip(self.get_upvector(data)[-1], -1.0, 1.0)
    return jp.rad2deg(jp.arccos(up_z))

  def _reward_center(self,data,init):
    feet_pos=self.get_feet_pos(data)
    weight=jp.array([1.,1.,0.])
    return jp.sum(jp.square(feet_pos-init)*weight)

  def _reward_body_height(self,data,info):
      body_height=data.qpos[2]
      heightscan=info["heightscan"]
      center_heightscan=heightscan[heightscan.shape[0]//2,heightscan.shape[1]//2,2]
      return jp.sum((body_height-center_heightscan-self._config.reward_config.base_feet_distance)**2)
  def _reward_contact(self,phase,contact):
      x = phase / (2 * jp.pi)
      stance_mask = x < gait.p_stance
      swing_mask = x >= gait.p_stance


      reward_mask = stance_mask & contact
      penalty_mask = swing_mask & contact

      reward_terms = reward_mask.astype(jp.float32)
      penalty_terms = penalty_mask.astype(jp.float32)

      reward = - jp.sum(penalty_terms)
      return reward

  def _reward_swing(
    self, data: mjx.Data, phase: jax.Array, p_des: jax.Array,H_max
    ) -> jax.Array:
        foot_pos_local=self.get_feet_pos(data)
        foot_z_local=foot_pos_local[...,-1]
        x = phase / (2 * jp.pi)

        swing_mask = x >= gait.p_stance  # swing phase
        reward_mask=jp.where(swing_mask,1.0,0.0)
        reward=jp.sum(jp.square(foot_z_local - p_des) * reward_mask)
        return reward

  def _reward_feet_phase(
      self, data: mjx.Data, phase: jax.Array, swing_height: jax.Array,swing_min:jax.Array
  ) -> jax.Array:

    foot_pos_local=self.get_feet_pos(data)
    foot_z_local=foot_pos_local[...,-1]
    rz = gait.get_z(phase, swing_height=swing_height,swing_min=swing_min)
    error = jp.sum(jp.square(foot_z_local - rz))
    return jp.exp(-error /  self._config.reward_config.phase_sigma)

  def _reward_tracking_lin_vel(
      self,
      commands: jax.Array,
      local_vel: jax.Array,
  ) -> jax.Array:
    # Tracking of linear velocity commands (xy axes).
    lin_vel_error = jp.sum(jp.square(commands[:2] - local_vel[:2]))
    return jp.exp(-lin_vel_error / self._config.reward_config.tracking_sigma)

  def _reward_tracking_ang_vel(
      self,
      commands: jax.Array,
      ang_vel: jax.Array,
  ) -> jax.Array:
    # Tracking of angular velocity commands (yaw).
    ang_vel_error = jp.square(commands[2] - ang_vel[2])
    return jp.exp(-ang_vel_error / self._config.reward_config.tracking_sigma)

  # Base-related rewards.

  def _cost_lin_vel_z(self, global_linvel) -> jax.Array:
    # Penalize z axis base linear velocity.
    return jp.square(global_linvel[2])

  def _cost_ang_vel_xy(self, global_angvel) -> jax.Array:
    # Penalize xy axes base angular velocity.
    return jp.sum(jp.square(global_angvel[:2]))

  def _cost_orientation(self, torso_zaxis: jax.Array) -> jax.Array:
    # Penalize non flat base orientation.
    return jp.sum(jp.square(torso_zaxis[:2]))

  # Energy related rewards.

  def _cost_torques(self, torques: jax.Array) -> jax.Array:
    # Penalize torques.
    return jp.sqrt(jp.sum(jp.square(torques))) + jp.sum(jp.abs(torques))

  def _cost_energy(
      self, qvel: jax.Array, qfrc_actuator: jax.Array
  ) -> jax.Array:
    # Penalize energy consumption.
    return jp.sum(jp.abs(qvel) * jp.abs(qfrc_actuator))

  def _cost_action_rate(
      self, act: jax.Array, last_act: jax.Array, last_last_act: jax.Array
  ) -> jax.Array:
    del last_last_act  # Unused.
    return jp.sum(jp.square(act - last_act))

  # Other rewards.

  def _reward_pose(self, qpos: jax.Array) -> jax.Array:
    # Stay close to the default pose.
    return jp.sum(jp.square(qpos - self._default_pose) * self._weights)

  def _cost_stand_still(
      self,
      commands: jax.Array,
      qpos: jax.Array,
  ) -> jax.Array:
    cmd_norm = jp.linalg.norm(commands)
    return jp.sum(jp.abs(qpos - self._default_pose)) * (cmd_norm < 0.01)

  def _cost_termination(self, done: jax.Array) -> jax.Array:
    # Penalize early termination.
    return done

  def _cost_joint_pos_limits(self, qpos: jax.Array) -> jax.Array:
    # Penalize joints if they cross soft limits.
    out_of_limits = -jp.clip(qpos - self._soft_lowers, None, 0.0)
    out_of_limits += jp.clip(qpos - self._soft_uppers, 0.0, None)
    return jp.sum(out_of_limits)

  # Feet related rewards.

  def _cost_feet_slip(
      self, data: mjx.Data, contact: jax.Array, info: dict[str, Any]
  ) -> jax.Array:
    cmd_norm = jp.linalg.norm(info["command"])
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
    vel_xy = feet_vel[..., :2]
    vel_xy_norm_sq = jp.sum(jp.square(vel_xy), axis=-1)
    return jp.sum(vel_xy_norm_sq * contact) * (cmd_norm > 0.01)

  def _cost_feet_clearance(self, data: mjx.Data,H_max) -> jax.Array:
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
    vel_xy = feet_vel[..., :2]
    vel_norm = jp.sqrt(jp.linalg.norm(vel_xy, axis=-1))
    foot_pos_local=self.get_feet_pos(data)
    foot_z_local=foot_pos_local[...,-1]
    delta = jp.abs(foot_z_local - (H_max+self._config.reward_config.swing_height))

    return jp.sum(delta * vel_norm)

  def _cost_feet_height(
      self,
      swing_peak: jax.Array,
      first_contact: jax.Array,
      info: dict[str, Any],
  ) -> jax.Array:
    cmd_norm = jp.linalg.norm(info["command"])
    error = swing_peak / self._config.reward_config.swing_height - 1.0
    return jp.sum(jp.square(error) * first_contact) * (cmd_norm > 0.01)

  def _reward_feet_air_time(
      self, air_time: jax.Array, first_contact: jax.Array, commands: jax.Array
  ) -> jax.Array:
    # Reward air time.
    cmd_norm = jp.linalg.norm(commands)
    rew_air_time = jp.sum((air_time - 0.5) * first_contact)
    rew_air_time *= cmd_norm > 0.01  # No reward for zero commands.
    return rew_air_time

  def _maybe_apply_perturbation(self, state: mjx_env.State) -> mjx_env.State:
    def gen_dir(rng: jax.Array) -> jax.Array:
        angle = jax.random.uniform(rng, minval=0.0, maxval=jp.pi * 2)
        return jp.array([jp.cos(angle), jp.sin(angle), 0.0])

    def apply_pert(state: mjx_env.State) -> mjx_env.State:
        t = state.info["pert_steps"] * self.dt

        # constant (0) vs sinusoidal (1)
        u_t = jp.where(
            state.info["perturbation_type"] == 0,
            1.0,  # constant scaling
            0.5 * jp.sin(jp.pi * t / state.info["pert_duration_seconds"]),  # sinusoidal
        )

        # Force: kg * m/s * 1/s = N
        force = (
            u_t
            * self._torso_mass
            * state.info["pert_mag"]
            / state.info["pert_duration_seconds"]
        )

        xfrc_applied = jp.zeros((self.mjx_model.nbody, 6))
        xfrc_applied = xfrc_applied.at[self._torso_body_id, :3].set(
            force * state.info["pert_dir"]
        )

        data = state.data.replace(xfrc_applied=xfrc_applied)
        state = state.replace(data=data)

        # reset counter if perturbation ends
        state.info["steps_since_last_pert"] = jp.where(
            state.info["pert_steps"] >= state.info["pert_duration"],
            0,
            state.info["steps_since_last_pert"],
        )
        state.info["pert_steps"] += 1
        return state

    def wait(state: mjx_env.State) -> mjx_env.State:
        state.info["rng"], rng = jax.random.split(state.info["rng"])
        state.info["steps_since_last_pert"] += 1

        xfrc_applied = jp.zeros((self.mjx_model.nbody, 6))
        data = state.data.replace(xfrc_applied=xfrc_applied)

        # Reset counters + pick new direction if starting new perturbation
        state.info["pert_steps"] = jp.where(
            state.info["steps_since_last_pert"] >= state.info["steps_until_next_pert"],
            0,
            state.info["pert_steps"],
        )
        state.info["pert_dir"] = jp.where(
            state.info["steps_since_last_pert"] >= state.info["steps_until_next_pert"],
            gen_dir(rng),
            state.info["pert_dir"],
        )
        return state.replace(data=data)

    return jax.lax.cond(
        state.info["steps_since_last_pert"] >= state.info["steps_until_next_pert"],
        apply_pert,
        wait,
        state,
    )


  def sample_command(self, rng: jax.Array, x_k: jax.Array) -> jax.Array:
    rng, y_rng, w_rng, z_rng = jax.random.split(rng, 4)
    y_k = jax.random.uniform(
        y_rng, shape=(3,), minval=self._cmd_u_min, maxval=self._cmd_u_max
    )
    z_k = jax.random.bernoulli(z_rng, self._cmd_b, shape=(3,))
    w_k = jax.random.bernoulli(w_rng, 0.5, shape=(3,))
    x_kp1 = x_k - w_k * (x_k - y_k * z_k)
    return x_kp1
