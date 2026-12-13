import json, math, numpy as np
from instancias import instancias
from meta import Instancia
def sa_hist(inst, rng, evals=10000, t0_frac=0.01, alfa=0.9995):
    x = inst.reparar(np.array([inst.valor_aleatorio(g, rng) for g in range(inst.G)])); fx = inst.evaluar(x); fb = fx; T = t0_frac * fx; H=[fb]
    for _ in range(evals - 1):
        y = x.copy()
        for g in rng.choice(inst.G, size=int(rng.integers(1, 3)), replace=False):
            y[g] = inst.valor_aleatorio(g, rng) if rng.random() < 0.5 else y[g] + int(rng.choice([-8, -4, 4, 8]))
        y = inst.reparar(y); fy = inst.evaluar(y)
        if fy <= fx or rng.random() < math.exp(-(fy - fx) / max(T, 1e-9)):
            x, fx = y, fy; fb = min(fb, fx)
        T *= alfa; H.append(fb)
    return H
def ga_hist(inst, rng, evals=10000, pop=50, pc=0.9):
    pm = 1.0 / inst.G
    P = [inst.reparar(np.array([inst.valor_aleatorio(g, rng) for g in range(inst.G)])) for _ in range(pop)]
    F = [inst.evaluar(p) for p in P]; H=list(np.minimum.accumulate(F)); F=np.array(F); n = pop
    while n < evals:
        elite = P[int(np.argmin(F))].copy(); hijos = [elite]; fh = [F.min()]
        while len(hijos) < pop and n < evals:
            a, b = [min(rng.choice(pop, 2, replace=False), key=lambda j: F[j]) for _ in range(2)]
            h = np.where(rng.random(inst.G) < 0.5, P[a], P[b]) if rng.random() < pc else P[a].copy()
            for g in np.where(rng.random(inst.G) < pm)[0]: h[g] = inst.valor_aleatorio(g, rng)
            h = inst.reparar(h); hijos.append(h); f=inst.evaluar(h); fh.append(f); n += 1; H.append(min(H[-1], f))
        P, F = hijos, np.array(fh)
    return H[:evals]
I = instancias(); out = {}
for nombre in ["I1 Base", "I2 Expansión de Ilave"]:
    inst = Instancia(*I[nombre][:2], fac=I[nombre][2])
    out[nombre] = {"SA": np.mean([sa_hist(inst, np.random.default_rng(s)) for s in range(10)], axis=0)[::50].tolist(),
                   "GA": np.mean([ga_hist(inst, np.random.default_rng(s)) for s in range(10)], axis=0)[::50].tolist()}
    print(nombre, flush=True)
json.dump(out, open("res_conv.json", "w"))
