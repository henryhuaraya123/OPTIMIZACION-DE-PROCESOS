import json, time, numpy as np, pyomo.environ as pyo
from multiprocessing import Pool
from modelo import construir_entero
from instancias import instancias
from meta import Instancia
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

D, R, fac = instancias()["I1 Base"]
inst = Instancia(D, R, fac=fac)

class Prob(ElementwiseProblem):
    def __init__(self): super().__init__(n_var=inst.G, n_obj=2, xl=0, xu=inst.Emax.astype(float), vtype=int)
    def _evaluate(self, x, out, *a, **k):
        f1, f2, pen = inst.evaluar(inst.reparar(x), separado=True)
        out["F"] = [f1 + 10 * pen, f2 + 10 * pen]

class Rep(Repair):
    def _do(self, problem, X, **kw): return np.array([inst.reparar(x) for x in X])

def nsga(seed):
    alg = NSGA2(pop_size=100, sampling=IntegerRandomSampling(), crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                mutation=PM(eta=20, vtype=float, repair=RoundingRepair()), repair=Rep(), eliminate_duplicates=True)
    t = time.time(); r = minimize(Prob(), alg, ("n_evals", 10000), seed=seed, verbose=False)
    F = np.atleast_2d(r.F); return seed, F.tolist(), time.time() - t

def exacto_frente(npts=25):
    t = time.time()
    m, _ = construir_entero(D=D, REQ=R, fac=fac, objetivo="equidad"); pyo.SolverFactory("cbc").solve(m, options={"seconds": 120})
    f2min, f1_at = pyo.value(m.f2), pyo.value(m.f1)
    m, _ = construir_entero(D=D, REQ=R, fac=fac, objetivo="viaje"); pyo.SolverFactory("cbc").solve(m, options={"seconds": 120})
    f1min, f2_at = pyo.value(m.f1), pyo.value(m.f2)
    pts = [(f1min, f2_at), (f1_at, f2min)]
    for eps in np.linspace(f2min, f2_at, npts)[1:-1]:
        m, _ = construir_entero(D=D, REQ=R, fac=fac, objetivo="viaje", eps=float(eps))
        r = pyo.SolverFactory("cbc").solve(m, options={"seconds": 60}, load_solutions=False)
        if len(r.solution) > 0 or str(r.solver.termination_condition) in ("optimal", "maxTimeLimit"):
            try:
                m.solutions.load_from(r); pts.append((pyo.value(m.f1), pyo.value(m.f2)))
            except Exception: pass
    P = np.array(pts); P = P[NonDominatedSorting().do(P, only_non_dominated_front=True)]
    return P[np.argsort(P[:, 0])].tolist(), time.time() - t

if __name__ == "__main__":
    front, tf = exacto_frente(); print("frente exacto", len(front), tf, flush=True)
    with Pool(2) as p: runs = p.map(nsga, range(30))
    E = np.array(front); ref = np.array([1.1 * E[:, 0].max(), 1.1 * E[:, 1].max()])
    hv = HV(ref_point=ref); hv_e = hv(E)
    hvs = [hv(np.array(F)[np.all(np.array(F) <= ref, axis=1)]) / hv_e if np.any(np.all(np.array(F) <= ref, axis=1)) else 0 for s, F, t in runs]
    json.dump(dict(frente=front, t_frente=tf, ref=ref.tolist(), hv_exacto=hv_e, hv_rel=hvs, t_nsga=[t for s, F, t in runs],
                   frente_nsga0=runs[0][1]), open("res_bi.json", "w"), indent=1)
    print("HV rel", np.mean(hvs), np.std(hvs), min(hvs), max(hvs), np.mean([t for s, F, t in runs]), flush=True)
