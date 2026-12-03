"""Side-view picture: what each sensor sees approaching a 5 cm drop and a
3 cm step up, while walking (estimated points, coloured by flagged or not)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import experiment as E, sensors as S

CFGS = [("胸 ToF 45°下向き", [S.chest_tof(45)], None),
        ("頭 ToF 30°下向き", [S.head_tof(30)], None),
        ("足先 ToF 20°下向き", [S.foot_tof("left", 20), S.foot_tof("right", 20)], None),
        ("深度カメラ(胸) 35°", [S.depth_cam()], None)]

def grab(specs, terrain, head, want_gap=0.15, seed=3):
    r = E.run_episode(terrain, specs, vx=0.4, reaction="none", seed=seed, T=9, record=True, head=head, att_bias=0.25,
                      edge_jitter=0.0)
    xe = r["x_edge"]
    best = None
    for fr in r["log"]:
        if fr["true_gap"] is None:
            continue
        if best is None or abs(fr["true_gap"] - want_gap) < abs(best["true_gap"] - want_gap):
            best = fr
    return best, xe

if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "IPAGothic", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharey=True)
    for col, (title, specs, head) in enumerate(CFGS):
        for row, terrain in enumerate([("drop", 0.05), ("up", 0.03)]):
            ax = axes[row, col]
            fr, xe = grab(specs, terrain, head)
            P = np.array(fr["est"]); Tt = np.array(fr["true"])
            m = np.isfinite(P[:, 2]) & (np.abs(P[:, 1]) < 0.08)
            gap = fr["true_gap"]
            # ground truth profile relative to the stance foot
            toe_edge = gap
            xs = np.linspace(-0.05, 0.6, 200)
            if terrain[0] == "drop":
                gt = np.where(xs < toe_edge + 0.035, 0, -terrain[1])
            else:
                gt = np.where(xs < toe_edge + 0.035, 0, terrain[1])
            ax.plot(xs * 100, gt * 100, color="0.3", lw=2, label="本当の床")
            ax.scatter(P[m, 0] * 100, P[m, 2] * 100, s=10, c="tab:blue", label="センサーが見た点")
            ax.axhline(2.0 if terrain[0] == "up" else -2.0, color="tab:red", ls=":", lw=1)
            ax.set_xlim(-5, 60); ax.set_ylim(-9, 6)
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(("5 cm の下り段差" if row == 0 else "3 cm の上り段差") + "\n高さ [cm]")
            if row == 1:
                ax.set_xlabel("足の間からの前方距離 [cm]")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("歩きながら 1 フレームで見えた床の点(段差の約 15 cm 手前、IMU+関節角で補正、起動時校正あり)")
    fig.tight_layout()
    fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "out/frames.png", dpi=110)
