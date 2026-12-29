import time
import sys
import torch 
import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_

from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
from  unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.go2.sport.sport_client import SportClient
# import configs.unitree_legged_const as go2
from deploy.common.rotation_helper import get_gravity_orientation, transform_imu_data
from deploy.common.remote_controller import RemoteController, KeyMap
import deploy.policy_net as pn
import deploy.safety as sf
import os
import subprocess
# from sensor_msgs_py import point_cloud2
# from sensor_msgs.msg import PointCloud2
import copy
import array
from collections import namedtuple
import sys
from typing import Iterable, List, NamedTuple, Optional

import numpy as np
try:
    from numpy.lib.recfunctions import (structured_to_unstructured, unstructured_to_structured)
except ImportError:
    pass

_DATATYPES = {
    1: np.dtype(np.int8),
    2: np.dtype(np.uint8),
    3: np.dtype(np.int16),
    4: np.dtype(np.uint16),
    5: np.dtype(np.int32),
    6: np.dtype(np.uint32),
    7: np.dtype(np.float32),
    8: np.dtype(np.float64),
}
_DUMMY_FIELD_PREFIX = 'unnamed_field'


def dtype_from_fields(fields, point_step=None):
    field_names, field_offsets, field_datatypes = [], [], []
    for i, field in enumerate(fields):
        datatype = _DATATYPES[field.datatype]
        name = field.name if field.name else f'{_DUMMY_FIELD_PREFIX}_{i}'
        assert field.count > 0
        for a in range(field.count):
            subfield_name = f'{name}_{a}' if field.count > 1 else name
            field_names.append(subfield_name)
            field_offsets.append(field.offset + a * datatype.itemsize)
            field_datatypes.append(datatype.str)
    dtype_dict = {'names': field_names, 'formats': field_datatypes, 'offsets': field_offsets}
    if point_step is not None:
        dtype_dict['itemsize'] = point_step
    return np.dtype(dtype_dict)

import robots.gait as gait
import argparse

num_heightscans=11
num_widthscans=9

_parser = argparse.ArgumentParser(description="Deploy real robot")
_parser.add_argument('--robot', type=str, default='go2', help='Robot name: go2 or anymal')
# Defaults = the lab policy (29/12/2026). Before, a forgotten --method/--level
# loaded Ntagkas's pgtt level03 policy (no level back, 3 cm steps).
_parser.add_argument('--method', type=str, default='robust', help='Method: robust (lab policy), real, pgtt, baseline, or wild')
_parser.add_argument('--level', type=str, default='nature10', help='Terrain level: nature10, level10, level03, etc.')
_parser.add_argument('--run', type=int, default=0, help='Run number')
_parser.add_argument('--command_type', type=str, default='controller', help='Command source: controller or fixed')
_parser.add_argument('--vx', type=float, default=0.2, help='Forward speed when using fixed command')
_parser.add_argument('--vy', type=float, default=0.0, help='Lateral speed when using fixed command')
_parser.add_argument('--yaw', type=float, default=0.0, help='Yaw rate when using fixed command')
_parser.add_argument('--network', type=str, default=None, help='Network interface for ChannelFactoryInitialize')
# Safety for the first lab tests (08/12/2026)
# Safety layer (28/12/2026): all thresholds in deploy/lab.yaml, see deploy/safety.py.
_parser.add_argument('--config', type=str, default='deploy/lab.yaml',
                     help='safety settings (thresholds, test stages, black box)')
_parser.add_argument('--stage', type=str, default=None,
                     help='test stage of lab.yaml: 1_stand, 2_slow, 3_normal, 4_full (default: its default_stage)')
_parser.add_argument('--no-blackbox', action='store_true', help='do not write logs_real/')
_parser.add_argument('--max-tilt', type=float, default=None,
                     help='deg: above this back tilt the robot sits down (default: lab.yaml tilt.sit_deg)')
_parser.add_argument('--max-speed', type=float, default=None,
                     help='m/s: cap on the forward/sideways command (default: from --stage)')
_parser.add_argument('--max-yaw', type=float, default=None,
                     help='rad/s: cap on the turning command (default: from --stage)')
_parser.add_argument('--cmd-rate', type=float, default=None,
                     help='m/s per s (and rad/s per s): how fast the command may change (default: from --stage)')
_parser.add_argument('--hm-scale', type=float, default=1.0,
                     help='heightmap scale; training uses 1.0 (the original deploy code had 1.5)')
_args, _ = _parser.parse_known_args()

CFG = sf.load_config(_args.config)
if _args.max_tilt is not None:
    CFG["tilt"]["sit_deg"] = _args.max_tilt
if _args.no_blackbox:
    CFG["blackbox"]["enabled"] = False
STAGE = _args.stage or CFG["default_stage"]
LIMITS = sf.stage_limits(CFG, STAGE, _args.max_speed, _args.max_yaw, _args.cmd_rate)
print(f"stage {STAGE}: max speed {LIMITS['max_speed']} m/s, max yaw {LIMITS['max_yaw']} rad/s, "
      f"command rate {LIMITS['cmd_rate']} /s", flush=True)

mode = _args.method
command_type = _args.command_type
filename = f"policies/policy_{_args.robot}_{_args.method}_{_args.level}_run{_args.run}"
print(f"policy: {filename}", flush=True)
cmd_fixed = np.array([_args.vx, _args.vy, _args.yaw])

PHASES=np.array([0.,np.pi,np.pi,0.])
ctrl_dt=0.02
pd_dt=0.005
_policy_decimation = round(ctrl_dt / pd_dt)
freq=2.
reorder=[3,4,5,0,1,2,9,10,11,6,7,8]
PosStopF = 2.146e9
VelStopF = 16000.0
cmd_scale=np.array([0.5,0.5,0.8])

def read_points(
        cloud,
        field_names: Optional[List[str]] = None,
        skip_nans: bool = False,
        uvs: Optional[Iterable] = None,
        reshape_organized_cloud: bool = False) -> np.ndarray:
    """
    Wrapper for ros2 point cloud and unitree point cloud. 
    Copied directly from point cloud library.
    """

    required_attrs = ['width', 'height', 'fields', 'point_step', 'data', 'is_bigendian', 'is_dense']
    for attr in required_attrs:
        assert hasattr(cloud, attr), f"Missing attribute: {attr}"

    if isinstance(cloud.data, list):
        buffer = bytes(cloud.data)
    else:
        buffer = cloud.data

    points = np.ndarray(
        shape=(cloud.width * cloud.height, ),
        dtype=dtype_from_fields(cloud.fields, point_step=cloud.point_step),
        buffer=buffer)


    if field_names is not None:
        assert all(field_name in points.dtype.names for field_name in field_names), \
            'Requests field is not in the fields of the PointCloud!'

        points = points[list(field_names)]


    if bool(sys.byteorder != 'little') != bool(cloud.is_bigendian):
        points = points.byteswap(inplace=True)

 
    if skip_nans and not cloud.is_dense:
        
        not_nan_mask = np.ones(len(points), dtype=bool)
        for field_name in points.dtype.names:
        
            not_nan_mask = np.logical_and(
                not_nan_mask, ~np.isnan(points[field_name]))
        
        points = points[not_nan_mask]

    
    if uvs is not None:
    
        if not isinstance(uvs, np.ndarray):
            uvs = np.fromiter(uvs, int)
    
        points = points[uvs]

    
    if reshape_organized_cloud and cloud.height > 1:
        points = points.reshape(cloud.width, cloud.height)

    return points
import cv2
import numpy as np


class Custom():

    def __init__(self):
        self.Kp = 60.0 #60.0 #20 #40
        self.Kd = 3. #2.0   #0.5  #1 
        self.time_consume = 0
        self.rate_count = 0
        self.sin_count = 0
        self.motiontime = 0

        self.low_cmd = unitree_go_msg_dds__LowCmd_()  
        self.low_state = None  
        self._targetPos_1 = [0.0, 1.36, -2.65, 0.0, 1.36, -2.65,
                             -0.2, 1.36, -2.65, 0.2, 1.36, -2.65]
        # self._targetPos_2 = [0.0, 0.67, -1.3, 0.0, 0.67, -1.3,
        #                     0.0, 0.67, -1.3, 0.0, 0.67, -1.3]

        self._targetPos_2= [0 ,0.9 ,-1.8 ,0 ,0.9, -1.8, 0 ,0.9, -1.8, 0 ,0.9, -1.8]
        self._targetPos_3= self._targetPos_2
        self._targetPos_3=self._targetPos_1
        # self._targetPos_3 = [0.0, 1.36, -2.65, 0.0, 1.36, -2.65,
        #                      -0.2, 1.36, -2.65, 0.2, 1.36, -2.65]

        self.startPos = [0.0] * 12
        self.duration_1 = int(2/pd_dt)
        self.duration_2 = int(0.5/pd_dt)
        self.duration_3 = int(5/pd_dt)
        self.duration_4 = int(1000/pd_dt)
        self.duration_5 = int(2/pd_dt)
        self.duration_6 = int(5/pd_dt)

        self.percent_1 = 0
        self.percent_2 = 0
        self.percent_3 = 0
        self.percent_4 = 0
        self.percent_5 = 0 
        self.percent_6 = 0 

        self.firstRun = True
        self.done = False

        # thread handling
        self.lowCmdWriteThreadPtr = None

        self.crc = CRC()
        
        self.counter=0
        self.qj=np.zeros(12)
        self.dqj=np.zeros(12)
        self.cmd=np.zeros(3)
        # self.obs=np.zeros(120)
        self.remote_controller = RemoteController()
        self.action=np.zeros(12)
        self.pd_counter=0
        self.policy_target=np.array(self._targetPos_2)
        self.default_pos=np.array(self._targetPos_2)
        self.action_scale=0.5
        if getattr(pn, "__file__", None) and not os.path.exists(filename):   # (test stand-ins have no file)
            raise SystemExit(f"no policy file {filename} (check --method / --level / --run)")
        self.policy_network=pn.policy_net(policy_file=filename)
        self.phase=PHASES
        self.dt=ctrl_dt
        # self.lin_vel=np.zeros(3)
        self.heightmap = np.full((num_heightscans, num_widthscans), 0.0)
        self.emergency=False
        self.cmd_smooth=np.zeros(3)   # rate-limited command given to the policy
        self.policy_armed = False
        self._arm_msg_printed = False
        # ---- safety layer ----
        self.clock = time.monotonic                       # replaced by deploy/test_safety.py
        self.monitor = sf.SafetyMonitor(CFG, clock=lambda: self.clock())
        self.deadman_key = getattr(KeyMap, CFG["deadman"]["button"])
        self.odom_xy, self.odom_yaw = None, 0.0
        self.level, self.causes = sf.OK, []
        self.cmd_raw = np.zeros(3)
        self.hm_clipped = 0
        self._b_was_down = False
        self._t_armed = None
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                    text=True, timeout=2).stdout.strip()
        except Exception:
            commit = "?"
        self.blackbox = sf.BlackBox(CFG, meta=dict(args=vars(_args), stage=STAGE, limits=LIMITS,
                                                   policy=filename, commit=commit,
                                                   started=time.strftime("%Y-%m-%d %H:%M:%S")))
    def Init(self):
        self.InitLowCmd()

        # create publisher #
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()

        # create subscriber # 
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)


        # self.lin_vel_subscriber = ChannelSubscriber("rt/aft_mapped_to_init", Odometry_)
        # self.lin_vel_subscriber.Init(self.LinVelMessageHandler, 10)


        self.heightmap_subscriber  = ChannelSubscriber("rt/elevation_heightmap", PointCloud2_)
        self.heightmap_subscriber.Init(self.HeightMapMessageHandler, 10)

        if CFG["geofence"]["enabled"]:
            self.odom_subscriber = ChannelSubscriber(CFG["geofence"]["topic"], Odometry_)
            self.odom_subscriber.Init(self.OdomMessageHandler, 10)


        self.sc = SportClient()  
        self.sc.SetTimeout(5.0)
        self.sc.Init()

        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()

        status, result = self.msc.CheckMode()
        while result['name']:
            self.sc.StandDown()
            self.msc.ReleaseMode()
            status, result = self.msc.CheckMode()
            time.sleep(1)

    def Start(self):
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=pd_dt, target=self.LowCmdWrite, name="writebasiccmd"
        )
        self.lowCmdWriteThreadPtr.Start()

    # Private methods
    def InitLowCmd(self):
        self.low_cmd.head[0]=0xFE
        self.low_cmd.head[1]=0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(20):
            self.low_cmd.motor_cmd[i].mode = 0x01  # (PMSM) mode
            self.low_cmd.motor_cmd[i].q= PosStopF
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].dq = VelStopF
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def LowStateMessageHandler(self, msg: LowState_):
        self.low_state = msg
        self.monitor.stamp("lowstate")
        self.remote_controller.set(self.low_state.wireless_remote)
        for i in range(12):
            index=reorder[i]
            self.qj[index] = self.low_state.motor_state[i].q
            self.dqj[index] = self.low_state.motor_state[i].dq

    # def LinVelMessageHandler(self, msg: Odometry_):
    #     linear = msg.twist.twist.linear        
    #     self.lin_vel[0]=linear.x
    #     self.lin_vel[1]=linear.y
    #     self.lin_vel[2]=linear.z
        # print(linear)
        # print("FR_0 motor state: ", msg.motor_state[go2.LegID["FR_0"]])
        # print("IMU state: ", msg.imu_state)
        # print("Battery state: voltage: ", msg.power_v, "current: ", msg.power_a)
    def HeightMapMessageHandler(self,msg:PointCloud2_):
        # Same layout as before (row = i // width, col = i % width), but the
        # new map is built apart and swapped in at once, so the policy never
        # reads a half-updated map, and it is checked before it is used.
        z = np.asarray(read_points(msg, field_names=("z",), skip_nans=False)["z"], dtype=np.float64)
        self._set_heightmap(z.reshape(-1, msg.width) if msg.width else z)

    def _set_heightmap(self, z):
        if np.shape(z) != (num_heightscans, num_widthscans):
            self.monitor.heightmap_rejected += 1
            self.monitor._say("hm_shape", f"SAFETY: heightmap of shape {np.shape(z)}, expected "
                              f"{(num_heightscans, num_widthscans)} - ignored")
            return
        z, n_nan = sf.clean_heightmap(z, CFG["heightmap"]["max_nan_fraction"])
        if z is None:                     # too many unknown cells: as if no map arrived
            self.monitor.heightmap_rejected += 1
            return
        self.heightmap = z
        self.monitor.stamp("heightmap")

    def OdomMessageHandler(self, msg: Odometry_):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.odom_xy = np.array([p.x, p.y])
        self.odom_yaw = float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self.monitor.stamp("odom")

    def _ls_extras(self):
        """Battery %, the 12 motor temperatures and the 4 foot forces from
        LowState (None where this SDK version has no such field)."""
        ls = self.low_state
        soc = getattr(getattr(ls, "bms_state", None), "soc", None)
        try:
            temps = np.array([ls.motor_state[i].temperature for i in range(12)], dtype=float)
        except Exception:
            temps = None
        try:
            feet = np.array(list(ls.foot_force)[:4], dtype=float)
        except Exception:
            feet = None
        return (None if soc is None else float(soc)), temps, feet

    def _tilt(self):
        return sf.tilt_deg_from_gravity(get_gravity_orientation(self.low_state.imu_state.quaternion))
        
    def LowCmdWrite(self):
        if self.low_state is None:          # nothing received yet: send nothing
            return
        if  self.remote_controller.button[KeyMap.A] == 1:
            self.emergency=True
        if self.policy_armed and not self.emergency:
            # LowState watchdog every 5 ms; the other rules (tilt, heightmap,
            # dead-man, ...) are checked at each policy step in run_policy.
            if self.monitor.check_lowstate() or self.monitor.sat:
                self.emergency = True
        if self.firstRun:
            for i in range(12):
                self.startPos[i] = self.low_state.motor_state[i].q
            self.firstRun = False

        self.percent_1 += 1.0 / self.duration_1
        self.percent_1 = min(self.percent_1, 1)
        if self.percent_1 < 1:
            for i in range(12):
                self.low_cmd.motor_cmd[i].q = (1 - self.percent_1) * self.startPos[i] + self.percent_1 * self._targetPos_1[i]
                self.low_cmd.motor_cmd[i].dq = 0
                self.low_cmd.motor_cmd[i].kp = self.Kp
                self.low_cmd.motor_cmd[i].kd = self.Kd
                self.low_cmd.motor_cmd[i].tau = 0

        if (self.percent_1 == 1) and (self.percent_2 <= 1):
            self.percent_2 += 1.0 / self.duration_2
            self.percent_2 = min(self.percent_2, 1)
            for i in range(12):
                self.low_cmd.motor_cmd[i].q = (1 - self.percent_2) * self._targetPos_1[i] + self.percent_2 * self._targetPos_2[i]
                self.low_cmd.motor_cmd[i].dq = 0
                self.low_cmd.motor_cmd[i].kp = self.Kp
                self.low_cmd.motor_cmd[i].kd = self.Kd
                self.low_cmd.motor_cmd[i].tau = 0

        if (self.percent_1 == 1) and (self.percent_2 == 1) and (self.percent_3 < 1):
            self.percent_3 += 1.0 / self.duration_3
            self.percent_3 = min(self.percent_3, 1)
            for i in range(12):
                self.low_cmd.motor_cmd[i].q = self._targetPos_2[i] 
                self.low_cmd.motor_cmd[i].dq = 0
                self.low_cmd.motor_cmd[i].kp = self.Kp
                self.low_cmd.motor_cmd[i].kd = self.Kd
                self.low_cmd.motor_cmd[i].tau = 0

        if (self.percent_1 == 1) and (self.percent_2 == 1) and (self.percent_3 == 1) and not self.policy_armed and not self.emergency:
            b_down = self.remote_controller.button[KeyMap.B] == 1
            problems = None
            if b_down and not self._b_was_down:
                soc, temps, _ = self._ls_extras()
                problems = self.monitor.ready_to_arm(
                    self._tilt(), self.remote_controller.button[self.deadman_key] == 1, soc, temps)
                if problems:
                    print("NOT ARMED: " + "; ".join(problems), flush=True)
            self._b_was_down = b_down
            if b_down and problems == []:
                self.policy_armed = True
                self._t_armed = self.clock()
                if self.odom_xy is not None:
                    self.monitor.set_fence_center(self.odom_xy)
                print("Policy armed! Starting execution...")
            else:
                if not self._arm_msg_printed:
                    print("Robot standing. Press B to start policy execution. Press A to sit down.")
                    self._arm_msg_printed = True
                for i in range(12):
                    self.low_cmd.motor_cmd[i].q = self._targetPos_2[i]
                    self.low_cmd.motor_cmd[i].dq = 0
                    self.low_cmd.motor_cmd[i].kp = self.Kp
                    self.low_cmd.motor_cmd[i].kd = self.Kd
                    self.low_cmd.motor_cmd[i].tau = 0

        if (self.percent_1 == 1) and (self.percent_2 == 1) and (self.percent_3 == 1) and self.policy_armed and (self.percent_4 < 1):
            self.percent_4 += 1.0 / self.duration_4
            self.percent_4 = min(self.percent_4, 1)
            if self.pd_counter % _policy_decimation == 0:
                self.policy_target = self.run_policy()
            self.pd_counter += 1
            for i in range(12):
                self.low_cmd.motor_cmd[i].q = self.policy_target[i]
                self.low_cmd.motor_cmd[i].dq = 0
                self.low_cmd.motor_cmd[i].kp = self.Kp
                self.low_cmd.motor_cmd[i].kd = self.Kd
                self.low_cmd.motor_cmd[i].tau = 0
        if (self.percent_1 == 1) and (self.percent_2 == 1) and (self.percent_3 == 1) and (self.percent_4 == 1) and (self.percent_5<1) or self.emergency:

            if self.percent_5<=1e-10:
                for i in range(12):
                    self.startPos[i] = self.low_state.motor_state[i].q
            self.percent_5 += 1.0 / self.duration_5
            self.percent_5 = min(self.percent_5, 1)
            if self.percent_5==1:
                self.percent_6 += 1.0 / self.duration_6
                self.percent_6 = min(self.percent_6, 1)
                for i in range(12):
                    self.low_cmd.motor_cmd[i].q = self._targetPos_3[i]
                    self.low_cmd.motor_cmd[i].dq = 0
                    self.low_cmd.motor_cmd[i].kp = self.Kp
                    self.low_cmd.motor_cmd[i].kd = self.Kd
                    self.low_cmd.motor_cmd[i].tau = 0
            else:
                for i in range(12):
                    self.low_cmd.motor_cmd[i].q = (1 - self.percent_5) * self.startPos[i] + self.percent_5 * self._targetPos_3[i]
                    self.low_cmd.motor_cmd[i].dq = 0
                    self.low_cmd.motor_cmd[i].kp = self.Kp
                    self.low_cmd.motor_cmd[i].kd = self.Kd
                    self.low_cmd.motor_cmd[i].tau = 0

    
        
        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher.Write(self.low_cmd)
    def run_policy(self):
        self.counter += 1
        
        quat = self.low_state.imu_state.quaternion
        
        ang_vel = np.array([self.low_state.imu_state.gyroscope], dtype=np.float32).reshape(3)
        
        gravity_orientation = get_gravity_orientation(quat)
        qj_obs = self.qj.copy()
        dqj_obs = self.dqj.copy()
        gait_freq=freq


        self.phase+=2*np.pi*gait_freq*self.dt
        self.phase=np.fmod(self.phase,2*np.pi)
        
        sin = np.sin(self.phase)
        cos = np.cos(self.phase)
        phase_obs = np.concatenate([cos, sin])
        z_values=self.heightmap.ravel()
        z_normal=z_values-np.min(z_values)
        z_normal*=_args.hm_scale   # training: 1.0 (original code: 1.5)
        # Never show the policy more than it ever saw in training (~0.39 m:
        # 0.29 m in a window of the training terrains x1.3 + noise): a chair,
        # a wall or a leg appears as the tallest map it knows, not as an
        # unknown value.
        hm_max = CFG["heightmap"]["clip_max"]
        self.hm_clipped = int(np.sum(z_normal > hm_max))
        z_normal = np.minimum(z_normal, hm_max)
        if command_type=="controller":
            self.cmd[0] = cmd_scale[0]*self.remote_controller.ly
            self.cmd[1] = cmd_scale[1]*self.remote_controller.lx * -1
            self.cmd[2] = cmd_scale[2]*self.remote_controller.rx * -1
        else:
            self.cmd=cmd_fixed.copy()
        # Keep the command inside what the policy was trained on and safe for
        # the test stage, and change it smoothly (no jumps from the sticks).
        self.cmd_raw = self.cmd.copy()
        vmax, wmax = LIMITS["max_speed"], LIMITS["max_yaw"]
        target = np.clip(self.cmd, [-vmax, -min(vmax, 0.3), -wmax], [vmax, min(vmax, 0.3), wmax])
        target, _, fence_cause = self.monitor.fence_filter(target, self.odom_xy, self.odom_yaw)
        if self.level == sf.SLOW:           # previous step asked to slow down
            target = np.zeros(3)
        step = LIMITS["cmd_rate"] * self.dt
        self.cmd_smooth = self.cmd_smooth + np.clip(target - self.cmd_smooth, -step, step)
        self.cmd = self.cmd_smooth.copy()
        num_actions = 12
        if mode=="baseline":
            obs = np.hstack([
                # linvel,#3
                ang_vel,#3
                gravity_orientation,#3
                qj_obs-self.default_pos,#12
                dqj_obs,#12
                # phase_obs,#8
                z_normal,#N*M
                # gait_freq,#1
                self.action,#12
                self.cmd,#3
                ])        # self.obs[:3]
        else:
            obs = np.hstack([
                    # linvel,#3
                    ang_vel,#3
                    gravity_orientation,#3
                    qj_obs-self.default_pos,#12
                    dqj_obs,#12
                    phase_obs,#8
                    z_normal,#N*M
                    gait_freq,#1
                    self.action,#12
                    self.cmd,#3
            ])        # self.obs[:3]
    
        # ---- network, only on finite inputs ----
        obs = np.asarray(obs, dtype=np.float64)
        obs_finite = bool(np.all(np.isfinite(obs)))
        t0 = time.perf_counter()
        action = self._infer(obs) if obs_finite else None
        policy_ms = 1e3 * (time.perf_counter() - t0)

        # ---- safety decision for this step ----
        soc, temps, feet = self._ls_extras()
        tilt = sf.tilt_deg_from_gravity(gravity_orientation)
        self.level, self.causes = self.monitor.evaluate(
            tilt_deg=tilt, deadman_held=self.remote_controller.button[self.deadman_key] == 1,
            soc=soc, motor_temps=temps, foot_force=feet, phase=self.phase,
            obs_finite=obs_finite, action=action)
        if fence_cause and fence_cause not in self.causes:
            self.causes = self.causes + [fence_cause]

        if self.level == sf.SIT or action is None:
            self.emergency = True
            target_dof_pos = self.policy_target          # hold; the sitting routine takes over
        else:
            self.action = action
            if mode=="wild":
                    oscilator_angles = gait.joint_trajectory(self.phase,-0.2,-0.3)
                    target_dof_pos = oscilator_angles + self.action * self.action_scale
            else:
                    target_dof_pos = self.default_pos + self.action * self.action_scale
            target_dof_pos = self.monitor.clip_targets(target_dof_pos)

        nan3 = np.full(3, np.nan)
        self.blackbox.add(
            t=self.clock() - (self._t_armed or 0.0), obs=obs.astype(np.float32),
            action=(np.zeros(12) if action is None else np.asarray(action)).astype(np.float32),
            target=np.asarray(target_dof_pos, dtype=np.float32), cmd_raw=self.cmd_raw, cmd=self.cmd.copy(),
            tilt=tilt, level=self.level, reasons=sum(sf.CAUSE_BIT[c] for c in set(self.causes)),
            hm_age=min(self.monitor.age("heightmap"), 99.0), ls_age=min(self.monitor.age("lowstate"), 99.0),
            odom=(nan3 if self.odom_xy is None else np.r_[self.odom_xy, self.odom_yaw]),
            soc=(np.nan if soc is None else soc), temps=(np.full(12, np.nan) if temps is None else temps),
            feet=(np.full(4, np.nan) if feet is None else feet), policy_ms=policy_ms,
            clipped=self.monitor.clipped_targets, foot_events=self.monitor.foot_events,
            hm_clipped=self.hm_clipped)
        return target_dof_pos

    def _infer(self, obs):
        obs_tensor=torch.tensor(np.asarray(obs).copy(), dtype=torch.float32).reshape((1,-1))
        return self.policy_network(obs_tensor).detach().numpy().squeeze()
    
    
if __name__ == '__main__':
    print("WARNING: Please ensure there are no obstacles around the robot while running this example.")
    input("Press Enter to continue...")

    if _args.network is not None:
        ChannelFactoryInitialize(0, _args.network)
    else:
        ChannelFactoryInitialize(0)

    custom = Custom()
    custom.Init()
    custom.Start()
    
    

    last_flush = time.monotonic()
    try:
        while True:
            if custom.percent_6 >= 1.0:
                time.sleep(1)
                print("Done!")
                sys.exit(-1)
            time.sleep(1)
            if time.monotonic() - last_flush >= CFG["blackbox"]["chunk"]:
                custom.blackbox.flush()
                last_flush = time.monotonic()
    finally:
        path = custom.blackbox.flush()
        if custom.blackbox.dir:
            print(f"black box saved in {custom.blackbox.dir}", flush=True)
