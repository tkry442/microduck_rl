"""Range-sensor models for the step-sensing study.

A sensor is a grid of zones (8x8 for the VL53L8CX, larger for a depth camera)
rigidly mounted on one robot body. Each frame:

  1. cast sub x sub rays per zone (mj_multiRay, terrain geoms only),
  2. aggregate each zone like a multizone ToF does (median of the sub-rays =
     the dominant surface in the zone; no return if most sub-rays miss),
  3. add range noise and drop zones outside [r_min, r_max],
  4. turn every zone into a 3D point using the robot's *estimated* pose
     (IMU attitude with bias/noise + joint encoders with backlash), and express
     it as (forward, lateral, height above the stance foot) in a gravity-aligned
     heading frame — exactly what an on-board consumer could compute.

The mount is specified in the robot's neutral standing pose: a point on a body
and an optical axis given as "pitch down from horizontal-forward". The local
transform is captured once at that pose, so the axis then follows the body as
it sways, which is the whole point of the study.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

import world

TRUNK_Z = 0.116   # trunk height of the settled neutral stand on flat ground


@dataclass
class SensorSpec:
    name: str
    body: str                       # body it is screwed to
    pos: tuple                      # mount point in WORLD at the neutral stand pose (x fwd, y left, z up)
    pitch_down_deg: float           # optical axis: pitch below horizontal-forward at neutral pose
    fov_h_deg: float = 45.0         # VL53L8CX: 45 x 45 (65 diag)
    fov_v_deg: float = 45.0
    nx: int = 8
    ny: int = 8
    sub: int = 3                    # sub-rays per zone side
    hz: float = 15.0
    r_min: float = 0.02
    r_max: float = 4.0
    noise_abs: float = 0.004        # 1-sigma, metres
    noise_rel: float = 0.01         # + fraction of range
    noise_quad: float = 0.0         # + q * range^2 (stereo: depth error grows with distance squared)
    dropout: float = 0.0            # probability a zone returns nothing (stereo on a textureless floor)
    zone_bias: float = 0.0          # per-zone fixed offset, uniform +-, metres (calibration residue)
    yaw_deg: float = 0.0            # mount yaw (feet sensors can toe out)
    # pose-estimation error model (only matters for the "estimated" points)
    joint_err_deg: float = 0.0      # extra rotation error of the chain trunk->sensor (backlash)
    only_in_stance: bool = False    # use frames only while this body's foot is on the ground
    stance_foot: str | None = None


@dataclass
class EstErr:
    """Attitude estimate error. bias drawn once per episode, noise per frame."""
    att_bias_deg: float = 1.0
    att_noise_deg: float = 0.3
    mode: str = "fk"                # "fk" = IMU + joint FK (on-board estimate); "naive" = rigid robot
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def __post_init__(self):
        self.bias = self.rng.normal(0, self.att_bias_deg, 2)

    def rot(self):
        r, p = np.radians(self.bias + self.rng.normal(0, self.att_noise_deg, 2))
        Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        return Ry @ Rx


def _small_rot(rng, sigma_deg):
    if sigma_deg <= 0:
        return np.eye(3)
    v = np.radians(rng.normal(0, sigma_deg, 3))
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Sensor:
    def __init__(self, spec: SensorSpec, duck: "world.Duck", rng=None):
        self.s = spec
        self.duck = duck
        m, d = duck.model, duck.data
        self.rng = rng if rng is not None else np.random.default_rng(1)
        self.bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, spec.body)
        assert self.bid >= 0, spec.body
        # capture local mount at the CURRENT pose (call right after spawn+settle,
        # i.e. the neutral stand pose). Heading frame at that time = world.
        Rb = d.xmat[self.bid].reshape(3, 3)
        pb = d.xpos[self.bid]
        cy, sy = np.cos(duck.yaw()), np.sin(duck.yaw())
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        # spec.pos is relative to a trunk at (0, 0, TRUNK_Z) facing +x
        mount = duck.trunk_pos() + Rz @ (np.asarray(spec.pos) - np.array([0.0, 0.0, TRUNK_Z]))
        self.p_local = Rb.T @ (mount - pb)
        pd, yw = np.radians(spec.pitch_down_deg), np.radians(spec.yaw_deg)
        # sensor frame in world at neutral: x = optical axis, y = left, z = up-ish
        fwd = np.array([np.cos(pd) * np.cos(yw), np.cos(pd) * np.sin(yw), -np.sin(pd)])
        left = np.array([-np.sin(yw), np.cos(yw), 0.0])
        up = np.cross(fwd, left)
        Rs_world = np.stack([fwd, left, up], axis=1)
        self.R_local = Rb.T @ (Rz @ Rs_world)
        # nominal (rigid-robot) mount for the naive estimator, in the heading frame
        lf, rf = duck.feet()
        self.sole = min(lf[2], rf[2]) - duck.spawn_ground
        mid = (lf[:2] + rf[:2]) / 2
        rel = Rz.T @ (mount - np.array([mid[0], mid[1], duck.spawn_ground]))
        self.nom_p = rel                      # (fwd, lat, height) of the sensor
        self.nom_R = Rs_world                 # axes in heading frame
        # zone directions (sensor frame), with sub-rays
        fh, fv = np.radians(spec.fov_h_deg), np.radians(spec.fov_v_deg)
        dirs = []
        self.zone_center = np.zeros((spec.ny, spec.nx, 3))
        for iy in range(spec.ny):
            for ix in range(spec.nx):
                for sy_ in range(spec.sub):
                    for sx_ in range(spec.sub):
                        ax = -fh / 2 + (ix + (sx_ + 0.5) / spec.sub) * fh / spec.nx   # +ax = left
                        ay = fv / 2 - (iy + (sy_ + 0.5) / spec.sub) * fv / spec.ny   # row 0 = top
                        v = np.array([1.0, np.tan(ax), np.tan(ay)])
                        dirs.append(v / np.linalg.norm(v))
                axc = -fh / 2 + (ix + 0.5) * fh / spec.nx
                ayc = fv / 2 - (iy + 0.5) * fv / spec.ny
                v = np.array([1.0, np.tan(axc), np.tan(ayc)])
                self.zone_center[iy, ix] = v / np.linalg.norm(v)
        self.dirs = np.array(dirs)                     # (nz*sub*sub, 3)
        self.nz = spec.nx * spec.ny
        self.bias = self.rng.uniform(-spec.zone_bias, spec.zone_bias, self.nz)
        self.period = 1.0 / spec.hz
        self.next_t = 0.0
        self.geomgroup = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        self._dist = np.zeros(len(self.dirs))
        self._gid = np.zeros(len(self.dirs), np.int32)
        if spec.stance_foot:
            self.foot_site = duck.site[spec.stance_foot]

    def pose(self):
        d = self.duck.data
        Rb = d.xmat[self.bid].reshape(3, 3)
        return d.xpos[self.bid] + Rb @ self.p_local, Rb @ self.R_local

    def due(self, t):
        if t + 1e-9 >= self.next_t:
            self.next_t += self.period
            return True
        return False

    def capture(self, est: EstErr):
        """One frame. Returns dict with per-zone true/est points (NaN = no return)."""
        m, d = self.duck.model, self.duck.data
        p, R = self.pose()
        W = self.dirs @ R.T
        mujoco.mj_multiRay(m, d, p, W.flatten(), self.geomgroup, 1, -1,
                           self._gid, self._dist, None, len(W), self.s.r_max * 1.5)
        dist = self._dist.copy()
        dist[self._gid < 0] = np.nan
        k = self.s.sub * self.s.sub
        dz = dist.reshape(self.nz, k)
        valid = np.sum(np.isfinite(dz), axis=1) > k / 2
        rng_ = np.where(valid, np.nanmedian(np.where(np.isfinite(dz), dz, np.nan), axis=1), np.nan) \
            if np.any(valid) else np.full(self.nz, np.nan)
        # measured range is along the zone centre (radial)
        sig = self.s.noise_abs + self.s.noise_rel * np.nan_to_num(rng_) + self.s.noise_quad * np.nan_to_num(rng_) ** 2
        meas = rng_ + self.bias + self.rng.normal(0, 1, self.nz) * sig
        meas[(meas < self.s.r_min) | (meas > self.s.r_max)] = np.nan
        if self.s.dropout > 0:
            meas[self.rng.random(self.nz) < self.s.dropout] = np.nan
        # --- true points (for ground truth) and estimated points ---
        zc = self.zone_center.reshape(-1, 3)
        true_pts = p + (zc @ R.T) * rng_[:, None]
        # estimated pose: attitude error rotates everything about the trunk;
        # chain error rotates the sensor's axis
        Ea = est.rot()
        Ej = _small_rot(self.rng, self.s.joint_err_deg)
        trunk = self.duck.trunk_pos()
        p_est = trunk + Ea @ (p - trunk)
        R_est = Ea @ R @ Ej
        est_pts = p_est + (zc @ R_est.T) * meas[:, None]
        lf, rf = self.duck.feet()
        lf_e = trunk + Ea @ (lf - trunk)
        rf_e = trunk + Ea @ (rf - trunk)
        ground_e = min(lf_e[2], rf_e[2]) - self.sole     # sole below the foot site
        ground_t = min(lf[2], rf[2]) - self.sole
        stance_xy = (lf[:2] + rf[:2]) / 2
        yaw = self.duck.yaw()
        c, s_ = np.cos(yaw), np.sin(yaw)

        def to_heading(P, gz):
            rel = P[:, :2] - stance_xy
            fwd = rel[:, 0] * c + rel[:, 1] * s_
            lat = -rel[:, 0] * s_ + rel[:, 1] * c
            return np.stack([fwd, lat, P[:, 2] - gz], axis=1)

        est_h = to_heading(est_pts, ground_e)
        if est.mode == "naive":
            # rigid robot: sensor assumed at its neutral mount, no IMU / FK
            if self.s.only_in_stance:
                # the foot is flat on the ground: its own pose is known
                fs = d.site_xpos[self.foot_site]
                Pn = np.array([*(fs[:2]), 0.0])
                fwd_f = (fs[0] - stance_xy[0]) * c + (fs[1] - stance_xy[1]) * s_
                lat_f = -(fs[0] - stance_xy[0]) * s_ + (fs[1] - stance_xy[1]) * c
                base = np.array([fwd_f, lat_f, 0.0]) + np.array([0.037, 0.0, self.nom_p[2]])
            else:
                base = self.nom_p
            est_h = base + (zc @ self.nom_R.T) * meas[:, None]
        # estimated sensor position in the same heading frame
        if est.mode == "naive":
            sens_h = base if self.s.only_in_stance else self.nom_p
        else:
            sens_h = to_heading(p_est[None, :], ground_e)[0]
        ok = True
        if self.s.only_in_stance:
            ok = bool(d.site_xpos[self.foot_site][2] - min(lf[2], rf[2]) < 0.004)
        return dict(t=self.duck.t, est=est_h, sensor_est=np.asarray(sens_h, float), true=to_heading(true_pts, ground_t),
                    meas=meas, sensor_z=p[2] - ground_t, ok=ok, stance_xy=stance_xy, yaw=yaw,
                    world_true=true_pts)


# ---------------------------------------------------------------------------
# Mounts. Positions are world coordinates at the neutral stand pose (trunk at
# x~0, ground z=0); see world.py. Head ToF site sits at ~(0.092, 0.025, 0.228).
# ---------------------------------------------------------------------------

def head_tof(pitch_down=0.0, **kw):
    return SensorSpec("head_tof", "jaw_soft", (0.092, 0.025, 0.228), pitch_down,
                      joint_err_deg=kw.pop("joint_err_deg", 1.0), **kw)


def chest_tof(pitch_down=45.0, **kw):
    return SensorSpec("chest_tof", "trunk_base", (0.042, 0.0, 0.110), pitch_down, **kw)


def foot_tof(side="left", pitch_down=20.0, **kw):
    y = 0.042 if side == "left" else -0.042
    return SensorSpec(f"foot_tof_{side}", f"ankle_{side}", (0.037, y, 0.018), pitch_down,
                      only_in_stance=kw.pop("only_in_stance", True), stance_foot=f"{side}_foot",
                      joint_err_deg=kw.pop("joint_err_deg", 0.0), **kw)


def depth_cam(body="trunk_base", pos=(0.042, 0.0, 0.130), pitch_down=35.0, **kw):
    """A small ToF depth camera (e.g. Arducam ToF / pmd flexx2 class),
    modelled at 40x30 zones (binned), 70x55 deg, 30 Hz, ~1% noise."""
    base = dict(fov_h_deg=70.0, fov_v_deg=55.0, nx=40, ny=30, sub=1, hz=30.0,
                r_min=0.07, r_max=2.0, noise_abs=0.003, noise_rel=0.01)
    base.update(kw)
    return SensorSpec("depth_cam", body, pos, pitch_down, **base)


PESSIMISTIC = dict(noise_abs=0.008, noise_rel=0.02, zone_bias=0.008)


def chest_tof_pair(pitch_down=45.0, toe_out=20.0, **kw):
    """Two chest VL53L8CX side by side, toed out +-toe_out deg: wider view."""
    return [SensorSpec("chest_tof_L", "trunk_base", (0.042, 0.025, 0.110), pitch_down, yaw_deg=toe_out, **kw),
            SensorSpec("chest_tof_R", "trunk_base", (0.042, -0.025, 0.110), pitch_down, yaw_deg=-toe_out, **kw)]


def chest_tof_near_far(**kw):
    """Two chest VL53L8CX stacked: one steep (near floor), one shallow (far)."""
    return [SensorSpec("chest_tof_near", "trunk_base", (0.042, 0.0, 0.105), 60.0, **kw),
            SensorSpec("chest_tof_far", "trunk_base", (0.042, 0.0, 0.118), 30.0, **kw)]


def stereo_cam(pitch_down=35.0, pess=False):
    """Small stereo camera on the chest (e.g. 5 cm baseline, 640x480 -> 80x60
    disparity, ~70 deg): depth error ~ d^2 * 0.25 px / (f * B) ~ 1.1 % of d^2,
    and plain floors have little texture, so many pixels have no depth."""
    return SensorSpec("stereo_cam", "trunk_base", (0.042, 0.0, 0.130), pitch_down,
                      fov_h_deg=70.0, fov_v_deg=55.0, nx=40, ny=30, sub=1, hz=15.0, r_min=0.10, r_max=2.0,
                      noise_abs=0.002, noise_rel=0.0, noise_quad=(0.022 if pess else 0.011),
                      dropout=(0.6 if pess else 0.3))


def laser_line(pitch_down=35.0, pess=False):
    """Line laser + camera (structured light): a laser sheet from the chest hits
    the floor ~16 cm ahead; the camera triangulates 60 points along the line
    with ~1 mm precision. One line per frame, 30 Hz."""
    return SensorSpec("laser_line", "trunk_base", (0.042, 0.0, 0.115), pitch_down,
                      fov_h_deg=60.0, fov_v_deg=0.5, nx=60, ny=1, sub=1, hz=30.0, r_min=0.05, r_max=0.6,
                      noise_abs=(0.003 if pess else 0.0015), noise_rel=(0.01 if pess else 0.005))
