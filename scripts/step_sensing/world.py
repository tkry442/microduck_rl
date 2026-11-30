"""Headless CPU world for the step-sensing study: MicroDuck + BAM actuators + a
deployed ONNX walking policy + simple terrain made of static boxes.

Reuses scripts/infer_policy.py (same BAM wiring, obs layout, default pose) so
the policy sees exactly what the deployment rehearsal feeds it.
"""
from __future__ import annotations

import os
import sys
import contextlib
import io

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import infer_policy as ip  # noqa: E402

SCENE = os.path.join(REPO, "src/mjlab_microduck/robot/microduck/scene_backlash.xml")  # velstand trains on the backlash twin
TERRAIN_GROUP = 0          # robot geoms are groups 2/3; ToF rays only see group 0
SPAWN_Z = 0.125


# ---------------------------------------------------------------------------
# Terrain: list of axis-aligned boxes (center xyz, half-size xyz). The floor
# plane at z=0 always exists. Everything is static (worldbody), group 0.
# ---------------------------------------------------------------------------

def terrain_flat():
    return [], 0.0


def terrain_drop(h, x_edge=0.6, angle_deg=0.0):
    """Robot starts on a platform of height h that ends at an edge through
    (x_edge, 0); the edge normal is rotated by angle_deg from +x (0 = edge
    square to the walking direction, 60 = met at a shallow slant)."""
    L = 3.0
    a = np.radians(angle_deg)
    n = np.array([np.cos(a), np.sin(a)])
    c = np.array([x_edge, 0.0]) - n * L
    return [((c[0], c[1], h / 2), (L, 3.0, h / 2), a)], h


def terrain_up(h, x_edge=0.6, angle_deg=0.0):
    """A step up of height h whose edge passes through (x_edge, 0)."""
    L = 3.0
    a = np.radians(angle_deg)
    n = np.array([np.cos(a), np.sin(a)])
    c = np.array([x_edge, 0.0]) + n * L
    return [((c[0], c[1], h / 2), (L, 3.0, h / 2), a)], 0.0


def terrain_stairs_down(h, n=3, run=0.25, x_edge=0.6):
    boxes = []
    top = h * n
    L = 3.0
    boxes.append(((x_edge - L, 0.0, top / 2), (L, 2.0, top / 2)))
    for i in range(1, n):
        z = top - i * h
        boxes.append(((x_edge + (i - 0.5) * run, 0.0, z / 2), (run / 2, 2.0, z / 2)))
    return boxes, top


def terrain_bumpy(amp=0.005, cell=0.08, seed=0, extent=3.0, x_start=-3.0):
    """Floor made of tiles with random heights in [0, amp], starting at
    x_start (flat before it). Small amp must NOT stop the robot; large amp
    should (the blind policy falls on >= 15 mm tiles)."""
    rng = np.random.default_rng(seed)
    boxes = []
    n = int((extent - x_start) / cell)
    for i in range(n):
        for j in range(int(1.2 / cell)):
            x = x_start + (i + 0.5) * cell
            y = -0.6 + (j + 0.5) * cell
            hz = rng.uniform(0.0, amp)
            if hz < 1e-4:
                continue
            boxes.append(((x, y, hz / 2), (cell / 2, cell / 2, hz / 2)))
    return boxes, 0.0


def build(boxes, vin=7.4, vin_drop_gain=0.1, foot_friction=None):
    spec = mujoco.MjSpec.from_file(SCENE)
    for k, box in enumerate(boxes):
        c, hs = box[0], box[1]
        yaw = box[2] if len(box) > 2 else 0.0
        g = spec.worldbody.add_geom()
        g.name = f"terrain_{k}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(c)
        g.size = list(hs)
        g.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        g.group = TERRAIN_GROUP
        g.rgba = [0.55, 0.5, 0.45, 1]
    # --- BAM wiring, identical to infer_policy.load_mujoco_with_bam ---
    from bam.mujoco import MujocoController
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, vin, None)
    kt = bam_model.kt.value
    R = bam_model.R.value
    force_limit = bam_model.actuator.vin * kt / R
    names = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                joint.solref_friction = ip.BAM_STIFF_SOLREF_FRICTION
                joint.solimp_friction = ip.BAM_STIFF_SOLIMP_FRICTION
                break
    model = spec.compile()
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)
    bam_ctrl = MujocoController(bam_model, names, model, data,
                                vin_drop_gain=vin_drop_gain if vin_drop_gain > 0 else None,
                                vin_min=ip.BAM_VIN_MIN)
    if foot_friction is not None:
        for g in range(model.ngeom):
            n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            if n in ("left_foot_collision", "right_foot_collision"):
                model.geom_friction[g, 0] = foot_friction
    return model, data, bam_ctrl


class Duck:
    """One robot + policy. step() advances one 50 Hz control step."""

    DECIMATION = 4

    def __init__(self, boxes, spawn_ground, onnx, seed=0, yaw=0.0, x0=0.0, y0=0.0,
                 vin=None, vin_drop_gain=None, delay=(0, 0), action_noise=0.0):
        self.rng = np.random.default_rng(seed)
        vin = vin if vin is not None else float(self.rng.uniform(*ip.BAM_VIN_RANGE))
        vdg = vin_drop_gain if vin_drop_gain is not None else float(self.rng.uniform(*ip.BAM_VIN_DROP_GAIN_RANGE))
        self.model, self.data, self.bam = build(boxes, vin=vin, vin_drop_gain=vdg)
        with contextlib.redirect_stdout(io.StringIO()):
            self.pol = ip.PolicyInference(self.model, self.data, walking_onnx_path=onnx,
                                          bam_ctrl=self.bam, new_cmd_obs=True,
                                          use_projected_gravity=True,
                                          delay_min_lag=delay[0], delay_max_lag=delay[1])
        m, d = self.model, self.data
        fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        a = m.jnt_qposadr[fj]
        d.qpos[a:a + 3] = [x0, y0, SPAWN_Z + spawn_ground]
        d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for i, qi in enumerate(self.pol.joint_qpos_indices):
            d.qpos[qi] = self.pol.default_pose[i]
        self.bam.reset(d.qpos)
        self.pol.set_position_targets(self.pol.default_pose)
        mujoco.mj_forward(m, d)
        self.trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self.site = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
                     for n in ("left_foot", "right_foot", "tof", "imu")}
        self.t = 0.0
        self.action_noise = action_noise
        self.head_cmd = np.zeros(4, np.float32)
        self.spawn_ground = spawn_ground

    # commands -------------------------------------------------------------
    def set_cmd(self, vx=0.0, vy=0.0, wz=0.0, head=None):
        if head is not None:
            self.pol.head_offset = np.asarray(head, np.float32)
        self.pol.vel_cmd = np.array([vx, vy, wz], np.float32)
        self.pol._update_command()

    def step(self):
        a = self.pol.infer()
        if self.action_noise > 0:
            a = a + self.rng.normal(0, self.action_noise, a.shape).astype(np.float32)
        self.pol.apply_action(a)
        for _ in range(self.DECIMATION):
            self.bam.update()
            mujoco.mj_step(self.model, self.data)
        self.t += self.DECIMATION * self.model.opt.timestep

    # state ------------------------------------------------------------------
    def trunk_pos(self):
        return self.data.xpos[self.trunk].copy()

    def trunk_R(self):
        return self.data.xmat[self.trunk].reshape(3, 3).copy()

    def tilt_deg(self):
        R = self.trunk_R()
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))

    def yaw(self):
        R = self.trunk_R()
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def fallen(self):
        return self.tilt_deg() > 50.0

    def feet(self):
        d = self.data
        return d.site_xpos[self.site["left_foot"]].copy(), d.site_xpos[self.site["right_foot"]].copy()


def heading_hold(duck, target_yaw=0.0, gain=2.0, limit=0.6):
    """Tiny yaw P-controller standing in for the runtime's heading hold, so a
    straight approach stays straight despite the policy's yaw drift."""
    err = (duck.yaw() - target_yaw + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(-gain * err, -limit, limit))
