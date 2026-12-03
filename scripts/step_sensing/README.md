# Step sensing study (simulation)

Can a range sensor on MicroDuck see a step or a ledge **while walking** (the
whole body sways) early enough to stop? CPU MuJoCo, BAM actuators, the deployed
`velstand.onnx`, backlash model — same wiring as `scripts/infer_policy.py`.

| file | what |
|---|---|
| `world.py` | robot + policy + box terrain (drop, step up, random tiles) |
| `sensors.py` | multizone ToF / depth-camera model (VL53L8CX 8x8 45°, 15 Hz; sub-rays per zone, range noise, per-zone bias), mounts (head, chest, toes, depth cam), pose estimate from IMU + joint FK with attitude bias, or a "naive" rigid-robot estimate |
| `experiment.py` | detectors (per-frame binned median, or a small fused height map) and a closed-loop episode: detect, remember the hazard, command 0 velocity 15 cm before it |
| `blind.py`, `blind_bumpy.py` | baseline: how high a step the policy survives without seeing it |
| `flat_noise.py` | apparent floor-height error on flat ground while walking |
| `record.py`, `sweep.py`, `final_sweep.py` | record frames once, sweep detector settings offline |
| `closed_loop.py` | final closed-loop matrix with the chosen settings |
| `figure_frames.py` | side-view figure of one frame per sensor |

Needs `mujoco==3.10.0` and bam at the `uv.lock` revision (PyPI bam 1.0.3 lacks
`vin_drop_gain`). The policy path is `experiment.ONNX`.

Headline (8 runs per terrain, full speed): with IMU+FK compensation and a
start-up floor calibration, a chest VL53L8CX pitched 45° down stopped ~10 cm
before every step (up >= 1.5 cm, down >= 3 cm; blind: 39/60 falls on the same
kind of steps) with 0/24 false stops on flat ground. Without sway compensation
head and toe sensors false-stop on flat ground every run.
