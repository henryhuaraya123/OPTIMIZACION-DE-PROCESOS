import json, time, sys, numpy as np, pyomo.environ as pyo
from multiprocessing import Pool
from scipy.stats import wilcoxon
from modelo import construir_entero
from instancias import instancias
from meta import Instancia, recocido, genetico

EVALS = 10000
INST = instancias()

def exacto(nombre):
    D, R, fac = INST[nombre]
    m, _ = construir_entero(D=D, REQ=R, fac=fac); t = time.time()
    r = pyo.SolverFactory("cbc").solve(m, options={"seconds": 300, "ratioGap": 0}); tt = time.time() - t
    ml, _ = construir_entero(D=D, REQ=R, fac=fac, entero=False); pyo.SolverFactory("cbc").solve(ml)
    viajes = [(i, k, s, round(m.d[i, k, s].value)) for (i, k, s) in m.VIAJE if m.z[i, k, s].value > 0.5]
    return dict(Z=pyo.value(m.obj), f1=pyo.value(m.f1), f2=pyo.value(m.f2), t=tt, lp=pyo.value(ml.obj),
                n_var=m.nvariables(), n_res=m.nconstraints(), viajes=viajes)

def corrida(args):
    nombre, metodo, semilla, extra = args
    D, R, fac = INST[nombre] if nombre in INST else extra
    inst = Instancia(D, R, fac=fac); rng = np.random.default_rng(semilla); t = time.time()
    if metodo == "SA": x, f = recocido(inst, rng, EVALS, t0_frac=extra if isinstance(extra, float) else 0.05)
    else: x, f = genetico(inst, rng, EVALS)
    return nombre, metodo, semilla, float(f), time.time() - t

if __name__ == "__main__":
    res = {"exacto": {}, "corridas": [], "ajuste": []}
    for n in INST:
        res["exacto"][n] = exacto(n); print(n, res["exacto"][n]["Z"], res["exacto"][n]["t"], flush=True)
        inst = Instancia(*INST[n][:2], fac=INST[n][2]); xg = inst.codicioso()
        res["exacto"][n]["codicioso"] = float(inst.evaluar(xg)); res["exacto"][n]["codicioso_pen"] = float(inst.evaluar(xg, True)[2])
    # ajuste de la temperatura inicial del recocido en una instancia distinta (traslados +15 %)
    from datos import docentes
    from instancias import req_con
    from datos import SECCIONES, SEDES
    aj = (docentes(), req_con({k: list(SECCIONES[k]) for k in SEDES}), 1.15)
    def aj_run(t0, s):
        inst = Instancia(*aj[:2], fac=aj[2]); return float(recocido(inst, np.random.default_rng(100 + s), EVALS, t0_frac=t0)[1])
    for t0 in (0.01, 0.05, 0.2):
        vals = [aj_run(t0, s) for s in range(5)]; res["ajuste"].append((t0, float(np.mean(vals)))); print("ajuste", t0, np.mean(vals), flush=True)
    tareas = [(n, met, s, None) for n in INST for met in ("SA", "GA") for s in range(30)]
    with Pool(2) as p:
        for k, r in enumerate(p.imap_unordered(corrida, tareas)):
            res["corridas"].append(r)
            if k % 20 == 0: print(k, r, flush=True)
    json.dump(res, open("res_mono.json", "w"), indent=1, default=str)
    print("fin", flush=True)
