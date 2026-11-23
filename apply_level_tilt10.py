"""Apply the level_tilt10 changes on top of the level-back branch (118a502).

Run from the repository root:  python apply_level_tilt10.py
- tilt_limit cost (-50) above 6 deg, metric over_10deg
- slower level commands +-0.4 / +-0.25 / +-0.6
- level reward gated by velocity tracking: x exp(-|v_cmd - v|^2 / 0.1)
- scales.level 0.5, max_stance_offset 0.12
- train.py: prints the new metric and keeps the slow commands for --method level
"""
import re
import sys
from pathlib import Path


def edit(path, old, new, count=1):
    p = Path(path)
    s = p.read_text()
    if new in s:
        print(f"  (already applied) {path}")
        return
    n = s.count(old)
    if n != count:
        sys.exit(f"ERROR: {path}: expected {count} match(es), found {n}:\n{old}")
    p.write_text(s.replace(old, new))
    print(f"  ok {path}")


def sub(path, pattern, repl):
    p = Path(path)
    s, n = re.subn(pattern, repl, p.read_text())
    if n != 1:
        sys.exit(f"ERROR: {path}: pattern {pattern!r} matched {n} times")
    p.write_text(s)
    print(f"  ok {path}")


if not Path("go2/robot_config.py").read_text().count("def level_config"):
    sys.exit("ERROR: level_config not found - checkout the level-back branch first")

# ---- go2/robot_config.py -------------------------------------------------
cfg = "go2/robot_config.py"
src = Path(cfg).read_text()
if "tilt_limit_deg" not in src:
    sub(cfg, r"(cfg\.reward_config\.scales\.level = )[0-9.]+", r"\g<1>0.5")
    sub(cfg, r"(cfg\.reward_config\.max_stance_offset = )[0-9.]+", r"\g<1>0.12")
    sub(cfg,
        r"(cfg\.reward_config\.max_swing_z = [^\n]*\n)(    return cfg\n)",
        r"\1"
        "    # Back tilt: \"level\" pulls towards 0 deg, \"tilt_limit\" punishes hard\n"
        "    # above 6 deg so the back stays under the 10 deg tolerance.\n"
        "    cfg.reward_config.scales.tilt_limit = -50.0\n"
        "    cfg.reward_config.tilt_limit_deg = 6.0\n"
        "    # The level reward only counts while the command is tracked, so the\n"
        "    # robot cannot \"win\" by standing still in front of a step.\n"
        "    cfg.reward_config.level_track_sigma = 0.1\n"
        "    # Slower walking: below the Crazyflie's 1 m/s xyVelMax.\n"
        "    cfg.command_config.u_max = [0.4, 0.25, 0.6]\n"
        "    cfg.command_config.u_min = [-0.4, -0.25, -0.6]\n"
        r"\2")
else:
    print(f"  (already applied) {cfg}")

# ---- robots/joystick_base.py ---------------------------------------------
jb = "robots/joystick_base.py"
edit(jb,
     '    metrics["tilt_deg"] = jp.zeros(())\n',
     '    metrics["tilt_deg"] = jp.zeros(())\n'
     '    metrics["over_10deg"] = jp.zeros(())\n')
edit(jb,
     '    state.metrics["tilt_deg"] = self._tilt_deg(data)\n',
     '    state.metrics["tilt_deg"] = self._tilt_deg(data)\n'
     '    state.metrics["over_10deg"] = (self._tilt_deg(data) > 10.0).astype(jp.float32)\n')
edit(jb,
     '        "level":self._reward_level(self.get_upvector(data)),\n',
     '        "level":self._reward_level(self.get_upvector(data))\n'
     '            * self._level_track_gate(info["command"], self.get_local_linvel(data)),\n'
     '        "tilt_limit":self._cost_tilt_limit(data),\n')
edit(jb,
     '  def _tilt_deg(self, data: mjx.Data) -> jax.Array:\n',
     '  def _level_track_gate(self, command: jax.Array, local_vel: jax.Array) -> jax.Array:\n'
     '    # 1 when the xy command is tracked, -> 0 when the robot ignores it.\n'
     '    sigma = self._config.reward_config.get("level_track_sigma", 0.1)\n'
     '    err = jp.sum(jp.square(command[:2] - local_vel[:2]))\n'
     '    return jp.exp(-err / sigma)\n'
     '\n'
     '  def _cost_tilt_limit(self, data: mjx.Data) -> jax.Array:\n'
     '    # 0 below tilt_limit_deg, grows fast above it (rad^2).\n'
     '    lim = jp.deg2rad(self._config.reward_config.get("tilt_limit_deg", 6.0))\n'
     '    tilt = jp.deg2rad(self._tilt_deg(data))\n'
     '    return jp.square(jp.maximum(0.0, tilt - lim))\n'
     '\n'
     '  def _tilt_deg(self, data: mjx.Data) -> jax.Array:\n')

# ---- training/train.py ---------------------------------------------------
tr = "training/train.py"
edit(tr,
     '    print("mean tilt (deg)",metrics["eval/episode_tilt_deg"]/average_steps)\n',
     '    print("mean tilt (deg)",metrics["eval/episode_tilt_deg"]/average_steps)\n'
     '  if "eval/episode_over_10deg" in metrics:\n'
     '    print("time above 10 deg (%)",100*metrics["eval/episode_over_10deg"]/average_steps)\n')
edit(tr,
     '  if args.eval_flag:\n      env_cfg.command_config.u_max',
     '  if args.method=="level":\n'
     '      pass  # slow command range from level_config()\n'
     '  elif args.eval_flag:\n      env_cfg.command_config.u_max')

print("Done. Check with: git diff --stat")
