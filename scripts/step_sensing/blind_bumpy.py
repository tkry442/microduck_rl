import numpy as np, json
from multiprocessing import Pool
import world
def run(a):
    amp, vx, seed = a
    boxes, g = world.terrain_bumpy(amp, seed=seed)
    duck = world.Duck(boxes, g, "/home/user/velstand.onnx", seed=seed, x0=-1.5)
    for i in range(int(14/0.02)):
        duck.set_cmd(vx, 0, world.heading_hold(duck)); duck.step()
        if duck.fallen(): return (amp, vx, True)
    return (amp, vx, False)
if __name__ == "__main__":
    jobs=[(a,vx,s) for a in (0.005,0.01,0.015,0.02) for vx in (0.25,0.4) for s in range(12)]
    with Pool(4) as p: res=p.map(run, jobs)
    for a in (0.005,0.01,0.015,0.02):
        for vx in (0.25,0.4):
            print(f"bumpy 0-{a*1000:.0f}mm cmd {vx}: fell {sum(r[2] for r in res if r[0]==a and r[1]==vx)}/12")
