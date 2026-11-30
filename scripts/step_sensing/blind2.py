import numpy as np, json
from multiprocessing import Pool
import experiment as E
from multi import TERRAINS
def job(a):
    t, s = a
    r = E.run_episode(t, [], vx=0.4, reaction="none", seed=s, T=12)
    return (t, r["fell"], r["crossed"])
if __name__ == "__main__":
    jobs = [(t, s) for t in TERRAINS[3:] for s in range(8)]
    with Pool(4) as p: res = p.map(job, jobs)
    for t in TERRAINS[3:]:
        g = [r for r in res if r[0] == t]
        print(t, "fell", sum(r[1] for r in g), "/", len(g), "crossed", sum(bool(r[2]) for r in g))
