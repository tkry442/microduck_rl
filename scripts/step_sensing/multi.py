"""Follow-up: do MORE sensors (or cameras / a line laser) help?
Closed loop, full speed, IMU+FK compensation with start-up calibration, typical noise."""
import json, sys
import numpy as np
from multiprocessing import Pool
import experiment as E, sensors as S

CHEST = dict(T_up=0.01, T_down=0.015, confirm=2, bin_m=0.08)
FOOT = dict(map=True, T_up=0.0125, T_down=0.02, n_min=6, cell=0.04)
HEAD = dict(map=True, T_up=0.015, T_down=0.02, n_min=12, cell=0.04)
DEPTH = dict(map=True, T_up=0.0125, T_down=0.02, n_min=120, cell=0.04)
LASER = dict(map=True, T_up=0.01, T_down=0.015, n_min=6, cell=0.04)
LASER_FINE = dict(map=True, T_up=0.007, T_down=0.012, n_min=6, cell=0.04)
STEREO = dict(map=True, T_up=0.0125, T_down=0.02, n_min=60, cell=0.04)

def cfg(name):
    if name == "chest":        sp = [S.chest_tof(45)]; d = {"chest_tof": CHEST}
    elif name == "chest_pair": sp = S.chest_tof_pair(); d = {"chest_tof_L": CHEST, "chest_tof_R": CHEST}
    elif name == "chest_nearfar": sp = S.chest_tof_near_far(); d = {"chest_tof_near": CHEST, "chest_tof_far": CHEST}
    elif name == "chest+foot": sp = [S.chest_tof(45), S.foot_tof("left", 20), S.foot_tof("right", 20)]; d = {"chest_tof": CHEST, "foot_tof_left": FOOT, "foot_tof_right": FOOT}
    elif name == "chest+head": sp = [S.chest_tof(45), S.head_tof(30)]; d = {"chest_tof": CHEST, "head_tof": HEAD}
    elif name == "depth":      sp = [S.depth_cam()]; d = {"depth_cam": DEPTH}
    elif name == "stereo":     sp = [S.stereo_cam()]; d = {"stereo_cam": STEREO}
    elif name == "laser":      sp = [S.laser_line()]; d = {"laser_line": LASER}
    elif name == "laser_fine": sp = [S.laser_line()]; d = {"laser_line": LASER_FINE}
    elif name == "chest+laser": sp = [S.chest_tof(45), S.laser_line()]; d = {"chest_tof": CHEST, "laser_line": LASER}
    return sp, d

TERRAINS = [("flat",), ("bumpy", 0.005), ("bumpy", 0.01),
            ("up", 0.01), ("up", 0.012), ("drop", 0.025), ("bumpy", 0.015), ("bumpy", 0.02),
            ("up", 0.02, 30.0), ("up", 0.02, 60.0), ("drop", 0.05, 30.0), ("drop", 0.05, 60.0)]
SAFE = lambda t: t[0] == "flat" or (t[0] == "bumpy" and t[1] <= 0.01)

def job(a):
    name, terrain, seed = a
    sp, d = cfg(name)
    r = E.run_episode(terrain, sp, vx=0.4, reaction="stop", seed=seed, T=12, att_bias=0.25, att_noise=0.3,
                      det_kw_by_sensor=d, react_dist=0.15)
    r["cfg"] = name
    return r

if __name__ == "__main__":
    names = sys.argv[1].split(","); seeds = int(sys.argv[2]); tag = sys.argv[3]
    jobs = [(n, t, s) for n in names for t in TERRAINS for s in range(seeds)]
    with Pool(4) as p:
        res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(f"out/multi_{tag}.json", "w"))
    for n in names:
        print("==", n)
        for t in TERRAINS:
            g = [r for r in res if r["cfg"] == n and tuple(r["terrain"]) == t]
            fell = sum(r["fell"] for r in g)
            if SAFE(t):
                print(f"  {str(t):24s} false-stop {sum(r['stopped'] for r in g)}/{len(g)} fell {fell}")
            else:
                ok = sum((not r["fell"]) and (not r["crossed"]) for r in g)
                gaps = [r["final_gap"] for r in g if not r["crossed"]]
                print(f"  {str(t):24s} safe-stop {ok}/{len(g)} fell {fell} stop-gap med {np.median(gaps)*100 if gaps else float('nan'):.0f}cm")
