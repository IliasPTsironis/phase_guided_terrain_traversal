# Quadruped locomotion with a level back

*[Ελληνική έκδοση](README.md)*

**Diploma thesis code**<br>
Ilias Panagiotis Tsironis<br>
Supervisor: Charalampos Bechlioulis<br>
Department of Electrical and Computer Engineering, University of Patras, Greece

![GO2 gait with the robust policy in adverse conditions](docs/figures/go2_gait.gif)

## Abstract

This repository contains the locomotion policy of the Unitree GO2 for the diploma thesis "Autonomous landing of a drone on a moving platform". The robot crosses rough terrain with steps of up to 10 cm without stopping, and keeps its back level so that it can serve as a landing platform for a quadrotor. The policy is trained with reinforcement learning (PPO [2]) as an extension of PGTT [1]. In adverse simulated conditions, falls decrease from 48/155 to 7/156 and 6/156 in two independent trainings.

The quadrotor simulator, the landing algorithms and the full results are in the main repository of the thesis: [autonomous-drone-landing-go2](https://github.com/IliasPTsironis/autonomous-drone-landing-go2).

> All results come from simulation. No experiments on the physical robot have been carried out.

## 1. Relation to PGTT

The code is derived from [PGTT](https://github.com/NtagkasAlex/phase_guided_terrain_traversal) (A. Ntagkas, C. Kiourt, K. Chatzilygeroudis), which provides the training environment, the gait controller, the network architecture and the deployment infrastructure. The original documentation is kept in [docs/PGTT_README.md](docs/PGTT_README.md).

The additions of this thesis are shown in full in the [comparison with the original code](https://github.com/IliasPTsironis/phase_guided_terrain_traversal/compare/main...level-climb):

| file | addition |
|---|---|
| `robots/joystick_base.py`, `go2/robot_config.py` | Per-leg stance targets, level-back reward, cost of falling, model of hardware imperfections (`level_*` methods) |
| `terrain/nature_terrain.py` | Generator of random stepped terrain |
| `deploy/record_go2.py`, `deploy/eval_go2.py` | Gait recording and batch evaluation of policies |
| `deploy/safety.py`, `deploy/lab.yaml`, `deploy/deploy_real.py` | Safety layer for deployment on the physical robot |
| `deploy/test_safety.py`, `deploy/sim2sim_demo.py` | Automated tests, and execution of the same software in simulation |
| `deploy/lab_check.py`, `deploy/show_blackbox.py` | Sensor check before a test, data analysis afterwards |
| [`experiments/`](experiments/) | Training and evaluation scripts |

## 2. Method

**Stance targets.** In PGTT all legs share one height target during stance, so the trunk follows the slope of the terrain. Here the target of leg $i$ is corrected with the terrain height $h_i$ under its foot:

$$z_i^{*} = z_0 + \mathrm{clip}\left(h_i - \tfrac{1}{4}\sum_{j} h_j,\ \pm 0.12\ \mathrm{m}\right)$$

**Level-back reward.** For tilt $\theta$, velocity command $v^{*}$ and horizontal velocity $v$:

$$r_{\mathrm{level}} = \exp\left(-\frac{\sin^2\theta}{0.05}\right)\exp\left(-\frac{\lVert v^{*}-v\rVert^2}{0.1}\right)$$

The second factor discourages standing still. An additional cost applies to tilt above 10°.

**Cost of falling.** The episode ends at 50° with an explicit penalty, outside the clipping of the reward to non-negative values. The discount factor is increased to 0.99.

**Randomisation.** Beyond the randomisation of PGTT, the final policy is trained with a control delay of 20 ms in half of the episodes, a height map delayed by up to 0.25 s, shifted by up to ±5 cm and scaled by 0.7–1.3, and external pushes.

**Training sequence.**

```mermaid
flowchart LR
  L[level] --> C[climb] --> F[fastf] --> S[safe_sigma] --> D[d99] --> R[real] --> B[robust]
```

## 3. Results

![Falls and back tilt per policy](docs/figures/gait_en.png)

**Figure 1.** (a) Falls and (b) time with back tilt above 10°, on 100 random terrains with steps up to 10 cm, with a command of 0.4 m/s and the full collision model. Bars are 95 % confidence intervals.

| adverse conditions | PGTT | `robust`, seed 0 | `robust`, seed 1 |
|---|---|---|---|
| falls per trial, stairs and natural terrain | 48/155 | 7/156 | 6/156 |
| time with tilt above 10°, natural terrain | 28.5 % | 0.1 % | 0.2 % |

Adverse conditions include control delay, height-map errors, reduced friction and motor gains, and pushes. PGTT was not trained with delays and errors of this kind. In ideal conditions no difference in falls is established. Full tables: [results/go2](https://github.com/IliasPTsironis/autonomous-drone-landing-go2/tree/main/results/go2).

## 4. Usage

Installation is described in the [main repository](https://github.com/IliasPTsironis/autonomous-drone-landing-go2/blob/main/docs/installation.md).

```bash
# test of the safety layer without a robot (37 tests)
python -m deploy.test_safety

# gait on natural terrain, adverse conditions
python deploy/record_go2.py --policy go2_robust_nature10_run0 --terrain terrains/nature10.npy --terrain-env 3 \
  --scenario nature --time 60 --seed 1 --speed 0.4 0.4 --commands level_fast --full-collision --stress --video gait.mp4

# final training, about 3 hours on an RTX 5070
METHOD=level_robust TASK=stairs PREFIX=go2_robust FROM=go2_real_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99" bash experiments/finetune.sh
```

Deployment on the physical robot (`deploy/deploy_real.py`) has not been tested experimentally. The limits in `deploy/lab.yaml` are initial values.

## 5. Citation

See [CITATION.cff](CITATION.cff). Please also cite PGTT when using the code.

## References

1. A. Ntagkas, C. Kiourt, K. Chatzilygeroudis, "PGTT: Phase-Guided Terrain Traversal for Perceptive Legged Locomotion", IEEE/RSJ IROS, 2026. [arXiv:2510.18348](https://arxiv.org/abs/2510.18348)
2. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms", 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
