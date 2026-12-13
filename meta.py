"""Decodificador, heurística codiciosa, recocido simulado y algoritmo genético
para la asignación de carga docente del Colegio Claudio Galeno."""
import math, numpy as np
from datos import SEDES, AREAS, LAMBDA, requerimiento, docentes
RT = {("Juliaca", "Puno"): 1.67, ("Puno", "Ilave"): 2.00, ("Juliaca", "Ilave"): 3.67}
def rt(a, b): return 0.0 if a == b else RT.get((a, b), RT.get((b, a)))
BD, DIAS, HMIN_VIAJE = 8, 5, 3
PEN = 10.0   # penalización por hora no cubierta

class Instancia:
    def __init__(self, D=None, REQ=None, nombre="", fac=1.0):
        self.nombre = nombre
        self.D = docentes() if D is None else D
        D = self.D
        self.REQ = REQ or {(a, k): requerimiento(a, k) for a in AREAS for k in SEDES}
        tot = {a: sum(self.REQ[a, k] for k in SEDES) for a in AREAS}
        self.meta = {i: tot[D.at[i, "area"]] / D[D.area == D.at[i, "area"]].hmax.sum() * D.at[i, "hmax"] for i in D.index}
        # genes: (docente itinerante, sede destino)
        self.genes = [(i, k) for i in D.index if D.at[i, "itin_max"] > 0 for k in SEDES if k != D.at[i, "sede_base"]]
        self.G = len(self.genes)
        self.cost = fac * np.array([rt(D.at[i, "sede_base"], k) for i, k in self.genes])
        self.Emax = np.array([D.at[i, "itin_max"] for i, k in self.genes])
        self.doc_idx = {i: n for n, i in enumerate(D.index)}
        self.gene_doc = np.array([self.doc_idx[i] for i, k in self.genes])
        self.grupos = []   # (area, sede, idx docentes locales, idx genes que importan a (a,k))
        for a in AREAS:
            for k in SEDES:
                loc = [self.doc_idx[i] for i in D.index[(D.area == a) & (D.sede_base == k)]]
                imp = [g for g, (i, kk) in enumerate(self.genes) if kk == k and D.at[i, "area"] == a]
                self.grupos.append((a, k, np.array(loc), np.array(imp, dtype=int), self.REQ[a, k]))
        self.hmin = D.hmin.values.astype(float); self.hmax = D.hmax.values.astype(float)
        self.M = np.array([self.meta[i] for i in D.index]); self.E = D.itin_max.values
        self.genes_de = {n: [g for g in range(self.G) if self.gene_doc[g] == n] for n in range(len(D))}

    def reparar(self, x):
        x = np.clip(np.round(x).astype(int), 0, None)
        x[(x > 0) & (x < HMIN_VIAJE)] = 0
        for n, gs in self.genes_de.items():
            if not gs: continue
            while x[gs].sum() > self.E[n]:
                g = gs[int(np.argmax(x[gs]))]
                x[g] = max(0, x[g] - (x[gs].sum() - self.E[n]))
                if 0 < x[g] < HMIN_VIAJE: x[g] = 0
        return x

    def evaluar(self, x, separado=False):
        """x: horas fuera de sede por gen (ya reparado). Devuelve Z o (viaje, desviación, penalización)."""
        dias = np.ceil(x / BD)
        viaje = float((self.cost * dias).sum())
        nd = len(self.hmax)
        away = np.bincount(self.gene_doc, weights=x, minlength=nd)
        dias_fuera = np.bincount(self.gene_doc, weights=dias, minlength=nd)
        lo = np.maximum(0, self.hmin - away)
        hi = np.minimum(self.hmax - away, BD * (DIAS - dias_fuera))
        hi = np.maximum(hi, 0)
        tgt = self.M - away
        desv, pen = 0.0, 0.0
        for a, k, loc, imp, R in self.grupos:
            Rp = R - (x[imp].sum() if len(imp) else 0)
            l, h, t = lo[loc], hi[loc], tgt[loc]
            if Rp > h.sum(): pen += Rp - h.sum(); Rp = h.sum()
            if Rp < l.sum(): pen += l.sum() - Rp; Rp = l.sum()
            v = l.copy(); r = Rp - l.sum()
            # fase 1: subir hasta floor(objetivo) (cada hora reduce la desviación)
            cap1 = np.clip(np.floor(t) - v, 0, h - v)
            add = self._repartir(cap1, r); v += add; r -= add.sum()
            # fase 2: la hora fraccionaria, primero donde la fracción es mayor
            if r > 0:
                cap2 = np.clip(np.ceil(t) - v, 0, h - v); frac = t - np.floor(t)
                for j in np.argsort(-frac):
                    if r <= 0: break
                    if cap2[j] > 0: v[j] += 1; r -= 1
            if r > 0:
                cap3 = h - v; add = self._repartir(cap3, r); v += add; r -= add.sum()
            desv += float(np.abs(v - t).sum())
        if separado: return viaje, desv, pen
        return viaje + LAMBDA * desv + PEN * pen

    @staticmethod
    def _repartir(cap, r):
        add = np.zeros_like(cap)
        if r <= 0: return add
        tot = cap.sum()
        if tot <= r: return cap.copy()
        # repartir r unidades enteras de forma pareja (el orden no cambia el costo en esta fase)
        for j in np.argsort(-cap):
            q = min(cap[j], r); add[j] = q; r -= q
            if r <= 0: break
        return add

    def valor_aleatorio(self, g, rng):
        E = self.Emax[g]
        return 0 if rng.random() < 0.5 else int(rng.integers(HMIN_VIAJE, E + 1))

    def codicioso(self):
        """Importa horas a cada grupo con déficit desde los itinerantes de la ruta más barata."""
        x = np.zeros(self.G, dtype=int); usado = np.zeros(len(self.hmax))
        cap_local = {}
        for a, k, loc, imp, R in self.grupos:
            cap_local[(a, k)] = self.hmax[loc].sum()
        deficits = sorted([(R - cap_local[(a, k)], a, k, imp) for a, k, loc, imp, R in self.grupos if R > cap_local[(a, k)]], reverse=True)
        for d, a, k, imp in deficits:
            for g in sorted(imp, key=lambda g: (self.cost[g], -self.Emax[g])):
                if d <= 0: break
                n = self.gene_doc[g]; libre = self.E[n] - usado[n]
                q = int(min(libre, max(d, HMIN_VIAJE)))
                if q >= HMIN_VIAJE: x[g] += q; usado[n] += q; d -= q
        return self.reparar(x)

def recocido(inst, rng, evals=10000, t0_frac=0.05, alfa=0.9995):
    x = inst.reparar(np.array([inst.valor_aleatorio(g, rng) for g in range(inst.G)]))
    fx = inst.evaluar(x); best, fbest = x.copy(), fx; T = t0_frac * fx
    for _ in range(evals - 1):
        y = x.copy()
        for g in rng.choice(inst.G, size=int(rng.integers(1, 3)), replace=False):
            y[g] = inst.valor_aleatorio(g, rng) if rng.random() < 0.5 else y[g] + int(rng.choice([-8, -4, 4, 8]))
        y = inst.reparar(y); fy = inst.evaluar(y)
        if fy <= fx or rng.random() < math.exp(-(fy - fx) / max(T, 1e-9)):
            x, fx = y, fy
            if fx < fbest: best, fbest = x.copy(), fx
        T *= alfa
    return best, fbest

def genetico(inst, rng, evals=10000, pop=50, pc=0.9):
    pm = 1.0 / inst.G
    P = [inst.reparar(np.array([inst.valor_aleatorio(g, rng) for g in range(inst.G)])) for _ in range(pop)]
    F = np.array([inst.evaluar(p) for p in P]); n = pop
    while n < evals:
        elite = P[int(np.argmin(F))].copy(); fe = F.min(); hijos = [elite]; fh = [fe]
        while len(hijos) < pop and n < evals:
            a, b = [min(rng.choice(pop, 2, replace=False), key=lambda j: F[j]) for _ in range(2)]
            h = np.where(rng.random(inst.G) < 0.5, P[a], P[b]) if rng.random() < pc else P[a].copy()
            for g in np.where(rng.random(inst.G) < pm)[0]: h[g] = inst.valor_aleatorio(g, rng)
            h = inst.reparar(h); hijos.append(h); fh.append(inst.evaluar(h)); n += 1
        P, F = hijos, np.array(fh)
    j = int(np.argmin(F)); return P[j], F[j]
