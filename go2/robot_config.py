"""Go2 robot configuration - all robot-specific parameters in one place."""

from etils import epath
from ml_collections import config_dict

# ---- Identity ----
ROBOT_NAME = "go2"
ROOT_PATH = epath.Path("go2")

# ---- XML paths ----
FEET_ONLY_FLAT_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_feetonly.xml"
FEET_ONLY_FLAT_STAIRS_XML = ROOT_PATH / "xmls" / "terrain_scene_mjx.xml"
TEST_STAIRS_XML = ROOT_PATH / "xmls" / "terrain_test_mjx.xml"
HUGE_STAIRS_XML = ROOT_PATH / "xmls" / "huge_stairs.xml"
FEET_ONLY_ROUGH_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_feetonly_rough_terrain.xml"
FULL_FLAT_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx.xml"
FULL_COLLISIONS_FLAT_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_mjx_fullcollisions_flat_terrain.xml"
# Stairs scene with the FULL collision model (body, thighs, calves collide too).
# Training on the feet-only scene let the level policy rest its calves/knees on
# step edges, which a real robot (and --full-collision tests) cannot do.
FULL_COLLISIONS_STAIRS_XML = ROOT_PATH / "xmls" / "terrain_scene_mjx_fullcol.xml"
FULL_COLLISIONS_ROBOT_XML = ROOT_PATH / "xmls" / "go2_mjx_fullcol.xml"


def _write_if_changed(path: epath.Path, txt: str) -> epath.Path:
  if not path.exists() or path.read_text() != txt:
    path.write_text(txt)
  return path


def full_collisions_robot_xml() -> epath.Path:
  """go2_mjx_feetonly.xml with the collision geoms of body, hips, thighs and
  calves switched on (contype 1 / conaffinity 2, like the feet: they hit the
  floor and the terrain boxes, not each other). Everything else - solver,
  foot contact parameters, the *_floor_found sensors - stays identical to the
  feet-only model the policy was trained with. More geom pairs are allowed
  per collision function, so the feet never lose contacts to the legs."""
  txt = (ROOT_PATH / "xmls" / "go2_mjx_feetonly.xml").read_text()
  old = '<default class="collision">\n        <geom group="3"/>'
  assert old in txt, "unexpected go2_mjx_feetonly.xml"
  txt = txt.replace(old, '<default class="collision">\n        <geom group="3" contype="1" conaffinity="2"/>')
  txt = txt.replace('<numeric data="25" name="max_geom_pairs"/>', '<numeric data="60" name="max_geom_pairs"/>')
  # MJX keeps at most max_contact_points contacts IN TOTAL per contact type
  # (all condim-1 contacts: feet, legs, body vs floor and boxes), choosing the
  # deepest ones. 4 was exactly one per foot; with the legs colliding a knee on
  # a step edge stole a foot's contact, the foot sank and the robot "crawled".
  txt = txt.replace('<numeric data="4" name="max_contact_points"/>', '<numeric data="16" name="max_contact_points"/>')
  return _write_if_changed(FULL_COLLISIONS_ROBOT_XML, txt)


def full_collisions_stairs_xml() -> epath.Path:
  """The stairs scene with the full-collision robot. Same bodies and geoms as
  the feet-only one, so BODY_ID_OFFSET / GEOM_ID_OFFSET stay valid."""
  full_collisions_robot_xml()
  txt = FEET_ONLY_FLAT_STAIRS_XML.read_text().replace("go2_mjx_feetonly.xml", "go2_mjx_fullcol.xml")
  return _write_if_changed(FULL_COLLISIONS_STAIRS_XML, txt)


def task_to_xml(task_name: str) -> epath.Path:
    if task_name == "stairs_full":
        full_collisions_stairs_xml()
    return {
        "flat_terrain": FEET_ONLY_FLAT_TERRAIN_XML,
        "stairs": FEET_ONLY_FLAT_STAIRS_XML,
        "stairs_full": FULL_COLLISIONS_STAIRS_XML,
        "test_stairs": TEST_STAIRS_XML,
        "rough_terrain": FEET_ONLY_ROUGH_TERRAIN_XML,
        "huge_stairs": HUGE_STAIRS_XML,
    }[task_name]


# ---- Body/Sensor names ----
FEET_SITES = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
FEET_GEOMS = ["FR", "FL", "RR", "RL"]
FEET_POS_SENSOR = ["FR_pos", "FL_pos", "RR_pos", "RL_pos"]
ROOT_BODY = "base"
UPVECTOR_SENSOR = "upvector"
GLOBAL_LINVEL_SENSOR = "global_linvel"
GLOBAL_ANGVEL_SENSOR = "global_angvel"
LOCAL_LINVEL_SENSOR = "local_linvel"
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"

# ---- Heightmap parameters ----
dist_x = 0.1
dist_y = 0.1
num_heightscans = 11
num_widthscans = 9

# ---- Randomization parameters ----
GEOM_ID_OFFSET = 57
BODY_ID_OFFSET = 14

# ---- Training defaults ----
TRAINING_DEFAULTS = dict(
    num_envs=8192,
    batch_size=1024,
    num_minibatches=16,
    gait_freq_override=[1, 3],
)

# ---- Deploy defaults ----
DEPLOY_DEFAULTS = dict(
    command=[0.6, 0.4, 0.0],
    gait_freq=2,
    policy_path="policies/pgtt",
    pert_enable=False,
    stairs_enabled=True,
    ros_velocity_scale=[0.5, 0.5, 1.0],
)

# ---- Environment configs ----
_global_pert_type = 0
_global_velocity_kick = [0.5, 2]
_global_kick_durations = [0.3, 1.8]
_global_kick_wait_times = [0.2, 2.0]

IMPL="warp"#"warp or "jax"
NCONMAX = 128 * TRAINING_DEFAULTS["num_envs"]
NJMAX = 512


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.005,
        episode_length=1000,
        vel_percentage=0.65,
        Kp=40.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        history_len=2,
        history_update_steps=5,
        soft_joint_pos_limit_factor=0.95,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
                heightscan=0.01,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.0,
                tracking_ang_vel=0.5,
                lin_vel_z=-2.0,
                ang_vel_xy=-0.05,
                orientation=-0.,
                dof_pos_limits=-0.0,
                pose=-0.5,
                termination=-1.0,
                stand_still=-0.0,
                torques=-0.000002,
                action_rate=-0.001,
                energy=-0.0,
                feet_clearance=-0.,
                feet_height=-0.,
                feet_slip=-0.,
                feet_air_time=0.,
                feet_phase=1.0,
                feet_swing=0.,
                body_height=-0.,
                contact=0.25,
                center=-0.,
            ),
            tracking_sigma=0.25,
            swing_height=-0.2,
            base_feet_distance=-0.3,
            phase_sigma=0.05,
        ),
        pert_config=config_dict.create(
            enable=False,
            velocity_kick=_global_velocity_kick,
            kick_durations=_global_kick_durations,
            kick_wait_times=_global_kick_wait_times,
            type=_global_pert_type,
        ),
        command_config=config_dict.create(
            u_max=[1.5, 0.8, 1.2],
            u_min=[-1.5, -0.8, -1.2],
            b=[0.9, 0.25, 0.5],
        ),
        gait_freq=[2, 6],
        heighmap_size=(num_heightscans, num_widthscans),
    )


def baseline_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.005,
        vel_percentage=0.65,
        episode_length=1000,
        Kp=40.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        history_len=2,
        history_update_steps=5,
        soft_joint_pos_limit_factor=0.95,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
                heightscan=0.01,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.0,
                tracking_ang_vel=0.5,
                lin_vel_z=-2.0,
                ang_vel_xy=-0.05,
                orientation=-0.,
                dof_pos_limits=-0.,
                pose=-0.5,
                termination=-1.0,
                stand_still=-0.0,
                torques=-0.000001,
                action_rate=-0.001,
                energy=-0.0,
                feet_clearance=-0.0,
                feet_height=-0.,
                feet_slip=-0.0,
                feet_air_time=1.0,
                feet_phase=0.0,
                feet_swing=0.,
                body_height=-0.,
                contact=0.,
                center=-0.,
            ),
            tracking_sigma=0.25,
            swing_height=-0.2,
            base_feet_distance=-0.3,
            phase_sigma=0.05,
        ),
        pert_config=config_dict.create(
            enable=False,
            velocity_kick=_global_velocity_kick,
            kick_durations=_global_kick_durations,
            kick_wait_times=_global_kick_wait_times,
            type=_global_pert_type,
        ),
        command_config=config_dict.create(
            u_max=[1.5, 0.8, 1.2],
            u_min=[-1.5, -0.8, -1.2],
            b=[0.9, 0.25, 0.5],
        ),
        gait_freq=[2, 6],
        heighmap_size=(num_heightscans, num_widthscans),
    )


def ablation_phase_only_config() -> config_dict.ConfigDict:
    """PGTT ablation: feet_phase reward only, contact reward disabled."""
    cfg = default_config()
    cfg.reward_config.scales.contact = 0.0
    return cfg


def ablation_contact_only_config() -> config_dict.ConfigDict:
    """PGTT ablation: contact reward only, feet_phase reward disabled."""
    cfg = default_config()
    cfg.reward_config.scales.feet_phase = 0.0
    return cfg


def level_config() -> config_dict.ConfigDict:
    """PGTT + horizontal back: per-leg stance targets and a level-body reward."""
    cfg = default_config()
    cfg.level_body = True
    cfg.reward_config.scales.level = 0.5
    cfg.reward_config.scales.ang_vel_xy = -0.1
    cfg.reward_config.level_sigma = 0.05        # ~6 deg tilt -> reward 0.37
    cfg.reward_config.max_stance_offset = 0.12  # m, limit of leg-length difference
    cfg.reward_config.max_swing_z = -0.10       # m, highest allowed swing target
    # Back tilt: "level" pulls towards 0 deg, "tilt_limit" punishes hard
    # above 6 deg so the back stays under the 10 deg tolerance.
    cfg.reward_config.scales.tilt_limit = -50.0
    cfg.reward_config.tilt_limit_deg = 6.0
    # The level reward only counts while the command is tracked, so the
    # robot cannot "win" by standing still in front of a step.
    cfg.reward_config.level_track_sigma = 0.1
    # Slower walking: below the Crazyflie's 1 m/s xyVelMax.
    cfg.command_config.u_max = [0.4, 0.25, 0.6]
    cfg.command_config.u_min = [-0.4, -0.25, -0.6]
    return cfg


def level_climb_config() -> config_dict.ConfigDict:
    """level + climbing (26/11/2026). The level policy stalled in front of the
    next step (route test: stuck 74-96 % of the time, even when meeting the
    steps at 0 deg). Two reasons:
    1. With slow commands (<= 0.4 m/s) and tracking_sigma 0.25, standing still
       still earns exp(-0.3^2/0.25) = 70 % of the tracking reward, so stopping
       is cheap. Here standing still earns 17 %.
    2. The tilt penalty started at 6 deg, while the drone landing tolerates
       10-15 deg. Climbing the next step needs a few degrees for a moment.
    """
    cfg = level_config()
    cfg.reward_config.tracking_sigma = 0.05       # standing at 0.3 m/s -> exp(-1.8) = 0.17
    cfg.reward_config.level_track_sigma = 0.03    # level reward only while really walking
    cfg.reward_config.tilt_limit_deg = 10.0       # penalty from 10 deg (tolerance 10-15 deg)
    return cfg


def level_fast_config() -> config_dict.ConfigDict:
    """level_climb with somewhat faster commands (01/12/2026), towards the
    estimated speed "sweet spot" (vx ~0.5-0.6, vy ~0.3, wz ~0.8): forward
    +-0.5 m/s (was 0.4), sideways +-0.3 (was 0.25), turning +-0.7 rad/s (was 0.6).
    The gait frequency during training is narrowed from [1, 3] Hz to
    [1.75, 2.5] Hz around the 2 Hz of the real robot: at 1 Hz a 0.5 m/s
    command needs 0.5 m steps on terrain cells of 0.35 m (impossible), at
    3 Hz every swing lasts only 0.17 s. Train it with --task_name stairs_full
    (full collision model) from the climb policy."""
    cfg = level_climb_config()
    cfg.command_config.u_max = [0.5, 0.3, 0.7]
    cfg.command_config.u_min = [-0.5, -0.3, -0.7]
    cfg.gait_freq_train = [1.75, 2.5]
    return cfg


def level_freeze_config() -> config_dict.ConfigDict:
    """level_fast + frozen stance reference (01/12/2026). Train feet-only
    (TASK=stairs) from go2_fastf. Aimed at the falls when stepping DOWN at
    0.5 m/s: the stance targets no longer jump when a swinging foot passes
    over a step edge (see _stance_offset in robots/joystick_base.py)."""
    cfg = level_fast_config()
    cfg.reward_config.freeze_stance_ref = True
    return cfg


def level_band_config() -> config_dict.ConfigDict:
    """level_fast with a tolerance band for the back (02/12/2026).

    Evaluation 02/12 (28 terrains, 150 s, 0.4 m/s, full collision): Ntagkas's
    pgtt policy falls 0.03 /min with 9 % of the time above 10 deg; fastf falls
    0.13 /min with 0.03 % above 10 deg. Keeping the back at exactly 0 deg on
    the way down narrows the support and costs stability, while the drone only
    needs < 10 deg. Both terms that ask for 0 deg are relaxed together:
      - level reward: full inside +-4 deg, decays only beyond it;
      - stance targets: 70 % of the level-back leg-length difference, i.e. the
        legs ask for ~4 deg on a 10 cm step instead of 0 deg.
    The tilt_limit penalty above 10 deg is unchanged. Train feet-only
    (TASK=stairs) from go2_fastf."""
    cfg = level_fast_config()
    cfg.reward_config.level_band_deg = 4.0
    cfg.reward_config.stance_offset_scale = 0.7
    return cfg


def level_safe_config() -> config_dict.ConfigDict:
    """level_fast + a real cost for falling (03/12/2026).

    Evaluation 02/12: fastf falls 0.13 /min, Ntagkas's pgtt 0.03 /min. In this
    code a fall is barely punished: the step reward is clipped at 0, the
    termination term is -1 x dt inside that clip, episodes end only when the
    robot is upside down, and with discount 0.97 the lost future reward is
    ~0.7 s worth. With the tilt_limit penalty, a 15 deg tilt already gives the
    same 0 reward as lying on the side, so the policy has no reason to prefer
    "almost fell" over "fell". Here:
      - an episode ends at 50 deg tilt (clearly falling);
      - that end costs fall_penalty = 5 outside the clip (about 2-3x the
        discounted value of walking on).
    Train feet-only (TASK=stairs) from go2_fastf."""
    cfg = level_fast_config()
    cfg.reward_config.fall_tilt_deg = 50.0
    cfg.reward_config.fall_penalty = 5.0
    return cfg


def level_safe_push_config() -> config_dict.ConfigDict:
    """level_safe + gentle random pushes on the trunk (03/12/2026): robustness
    to disturbances (a slipping foot, the drone landing, a bump in the lab).
    0.1-0.5 m/s velocity change spread over 0.2-0.5 s, every 2-6 s (Ntagkas's
    defaults, 0.5-2 m/s every 0.2-2 s, are much stronger and off)."""
    cfg = level_safe_config()
    cfg.pert_config.enable = True
    cfg.pert_config.velocity_kick = [0.1, 0.5]
    cfg.pert_config.kick_durations = [0.2, 0.5]
    cfg.pert_config.kick_wait_times = [2.0, 6.0]
    return cfg


def level_safe_sigma_config() -> config_dict.ConfigDict:
    """Ablation 1 (03/12/2026): level_safe with Ntagkas's speed tracking
    (tracking_sigma 0.25, level_track_sigma 0.1 as in level_config) instead of
    the strict 0.05 / 0.03 of level_climb. Question: does "insisting" on the
    commanded speed make the robot push on when it slips at an edge?"""
    cfg = level_safe_config()
    cfg.reward_config.tracking_sigma = 0.25
    cfg.reward_config.level_track_sigma = 0.1
    return cfg


def level_safe_notilt_config() -> config_dict.ConfigDict:
    """Ablation 2 (03/12/2026): level_safe without the hard tilt penalty above
    10 deg (tilt_limit 0); the level reward still pulls towards 0 deg.
    Question: does the -50 penalty block the recovery motions that need a
    short moment of larger tilt?"""
    cfg = level_safe_config()
    cfg.reward_config.scales.tilt_limit = 0.0
    return cfg


def level_safe_nooffset_config() -> config_dict.ConfigDict:
    """Ablation 3 (03/12/2026): level_safe without the per-leg stance targets
    (stance_offset_scale 0: the legs get Ntagkas's equal targets); only the
    level reward asks for a horizontal back. Question: do the unequal leg
    lengths on the way down narrow the support and cause the falls?"""
    cfg = level_safe_config()
    cfg.reward_config.stance_offset_scale = 0.0
    return cfg


def level_safe_sigma_notilt_config() -> config_dict.ConfigDict:
    """Ablations 1 + 2 together (04/12/2026). Ablation results (56 terrains,
    0.4 m/s, full collision): falls fastf 23, safe 18, safe_sigma 13,
    safe_notilt 16, safe_nooffset 22, pgtt 5. The strict speed tracking is the
    main cost in stability; the stance offsets are not. This combines the two
    changes that helped: Ntagkas's speed tracking and no hard tilt penalty."""
    cfg = level_safe_sigma_config()
    cfg.reward_config.scales.tilt_limit = 0.0
    return cfg


def level_real_config() -> config_dict.ConfigDict:
    """level_safe_sigma prepared for the real robot (08/12/2026). Train with
    EXTRA="--discount 0.99" (d99: falls on 10 cm stairs 12 -> 6 of 56, as
    Ntagkas's 5) from go2_d99, on stairs and natural terrain.
    Adds what the simulator does not have and the real GO2 does:
      - control latency: in 50 % of the episodes the motors get the action of
        the previous step (+20 ms);
      - LiDAR heightmap 0-0.15 s old (the robot has moved on) and localised
        with +-3 cm error; height noise +-2 cm instead of +-1 cm;
      - gentle pushes (0.1-0.5 m/s every 2-6 s): a slipping foot, a bump, the
        drone landing.
    Domain randomisation (friction 0.4-1.0, masses +-10 %, trunk +-1 kg,
    CoM +-5 cm, Kp/Kd +-10 %) is already on for every method."""
    cfg = level_safe_sigma_config()
    cfg.sim2real = config_dict.create(act_delay_prob=0.5, hm_lag_max=0.15, hm_xy_noise=0.03)
    cfg.noise_config.scales.heightscan = 0.02
    cfg.pert_config.enable = True
    cfg.pert_config.velocity_kick = [0.1, 0.5]
    cfg.pert_config.kick_durations = [0.2, 0.5]
    cfg.pert_config.kick_wait_times = [2.0, 6.0]
    return cfg



def level_robust_config() -> config_dict.ConfigDict:
    """level_real with a wider safety margin for the lab (08/12/2026). Train
    with EXTRA="--discount 0.99" from go2_real.
      - LiDAR heightmap up to 0.25 s old (was 0.15) and +-5 cm localisation
        error (was +-3 cm): more than we expect, so the robot has a margin;
      - 20 % of the episodes with a perfect map: go2_real got stuck more with
        the simulator's perfect map (stairs: stuck 10 normal vs 3 stress);
      - step heights seen x0.7-1.3 per episode: the real LiDAR may show a
        10 cm step as 7 or 13 cm (Ntagkas's deploy scaled the map x1.5).
    Everything else (latency, pushes, randomisation) as level_real."""
    cfg = level_real_config()
    cfg.sim2real = config_dict.create(act_delay_prob=0.5, hm_lag_max=0.25, hm_xy_noise=0.05,
                                      clean_prob=0.2, hm_scale_min=0.7, hm_scale_max=1.3)
    return cfg

def level_robust_cc_config() -> config_dict.ConfigDict:
    """level_robust with a "clean" critic (28/12/2026). The value network
    (training only, not on the robot) sees the true state: no sensor noise and
    the true heightmap, instead of the noisy, late, shifted, scaled map the
    actor sees. Same size as before (156), so it continues from go2_robust:
    METHOD=level_robust_cc FROM=go2_robust_nature10_run0 EXTRA="--discount 0.99".
    The actor, its observation and every reward are those of level_robust."""
    cfg = level_robust_config()
    cfg.critic_clean = True
    return cfg

def level_full_config() -> config_dict.ConfigDict:
    """level_climb for the full collision model (26/11/2026). Trained with
    body, thighs and calves colliding, the policy kept the back level by
    sinking the trunk to ~10 cm above the step and crawled / got stuck (test:
    stuck 89-99 %). Here the trunk must stay at least min_body_height above
    the ground under it (nominal standing height ~0.27 m)."""
    cfg = level_climb_config()
    cfg.reward_config.scales.body_low = -150.0
    cfg.reward_config.min_body_height = 0.22
    return cfg


def wild_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.005,
        vel_percentage=0.65,
        episode_length=1000,
        Kp=40.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        history_len=2,
        history_update_steps=5,
        soft_joint_pos_limit_factor=0.95,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
                heightscan=0.01,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.0,
                tracking_ang_vel=0.5,
                lin_vel_z=-2.0,
                ang_vel_xy=-0.05,
                orientation=-0.2,
                dof_pos_limits=-1.0,
                pose=-0.2,
                termination=-1.0,
                stand_still=-0.,
                torques=-0.00002,
                action_rate=-0.005,
                energy=-0.00005,
                feet_clearance=0.1,
                feet_height=-0.,
                feet_slip=-0.1,
                feet_air_time=0.0,
                feet_phase=0.0,
                feet_swing=0.,
                body_height=-0.,
                contact=0.,
                center=-0.,
            ),
            tracking_sigma=0.25,
            swing_height=-0.2,
            base_feet_distance=-0.3,
            phase_sigma=0.05,
        ),
        pert_config=config_dict.create(
            enable=False,
            velocity_kick=_global_velocity_kick,
            kick_durations=_global_kick_durations,
            kick_wait_times=_global_kick_wait_times,
            type=_global_pert_type,
        ),
        command_config=config_dict.create(
            u_max=[1.5, 0.8, 1.2],
            u_min=[-1.5, -0.8, -1.2],
            b=[0.9, 0.25, 0.5],
        ),
        gait_freq=[2, 6],
        heighmap_size=(num_heightscans, num_widthscans),
    )
