import numpy as np, pandas as pd, pulp
SEDES = ["Juliaca", "Puno", "Ilave"]
GRADOS = ["1°", "2°", "3°", "4°", "5°", "Pre"]
SECCIONES = pd.DataFrame({"Juliaca": [8, 8, 7, 6, 6, 3], "Puno": [5, 5, 4, 4, 4, 2], "Ilave": [3, 3, 2, 2, 2, 1]}, index=GRADOS)
ESTUDIANTES_PROM = {"Juliaca": 38, "Puno": 34, "Ilave": 30}
AREAS = ["Matemática", "Comunicación", "CyT", "Historia", "Inglés"]
HORAS = pd.DataFrame({"Secundaria (1°–5°)": [8, 6, 5, 4, 3], "Preuniversitario": [10, 6, 6, 4, 2]}, index=AREAS)
PLANTILLA = {  # sede: (n TC, n TP, itinerantes TC, itinerantes TP)
    "Matemática":   {"Juliaca": (8, 3, 1, 0), "Puno": (7, 4, 3, 1), "Ilave": (2, 1, 0, 0)},
    "Comunicación": {"Juliaca": (7, 2, 3, 0), "Puno": (5, 3, 1, 0), "Ilave": (1, 1, 0, 0)},
    "CyT":          {"Juliaca": (5, 2, 1, 0), "Puno": (4, 4, 1, 1), "Ilave": (1, 2, 0, 0)},
    "Historia":     {"Juliaca": (4, 2, 1, 0), "Puno": (3, 3, 1, 0), "Ilave": (1, 1, 0, 0)},
    "Inglés":       {"Juliaca": (2, 5, 0, 1), "Puno": (1, 4, 1, 1), "Ilave": (0, 2, 0, 0)}}
CONTRATO = {"TC": (20, 30), "TP": (10, 20)}           # (h mín, h máx) semanales
ITIN = {("Puno", "TC"): 12, ("Puno", "TP"): 8, ("Juliaca", "TC"): 6, ("Juliaca", "TP"): 4}
TAU = {("Juliaca", "Puno"): 0.42, ("Puno", "Ilave"): 0.50, ("Juliaca", "Ilave"): 0.92}   # h muertas por h dictada fuera
AULAS = {"Juliaca": 40, "Puno": 26, "Ilave": 14}
BLOQUES = 40          # bloques semanales por aula (5 días × 8 bloques)
OTRAS_H = 14          # horas semanales de otras áreas (DPCC, EPT, Arte, Tutoría…) por sección de secundaria
LAMBDA = 0.15         # peso de 1 h de desviación de equidad frente a 1 h muerta

def tau(a, b): return 0.0 if a == b else TAU.get((a, b), TAU.get((b, a)))

def requerimiento(a, k):
    return int(SECCIONES[k].iloc[:5].sum() * HORAS.at[a, "Secundaria (1°–5°)"] + SECCIONES[k].iloc[5] * HORAS.at[a, "Preuniversitario"])

def docentes():
    filas = []
    for a in AREAS:
        c = 1
        for k in SEDES:
            tc, tp, itc, itp = PLANTILLA[a][k]
            for j in range(tc + tp):
                ctr = "TC" if j < tc else "TP"
                es_itin = (j < itc) if ctr == "TC" else (j - tc < itp)
                hmin, hmax = CONTRATO[ctr]
                filas.append(dict(docente=f"{a[:3].upper()}{c:02d}", area=a, sede_base=k, contrato=ctr,
                                  hmin=hmin, hmax=hmax, itin_max=ITIN.get((k, ctr), 0) if es_itin else 0)); c += 1
    return pd.DataFrame(filas).set_index("docente")

def construir(D=None, req_extra=None):
    D = docentes() if D is None else D
    REQ = {(a, k): requerimiento(a, k) for a in AREAS for k in SEDES}
    if req_extra: REQ.update({key: REQ[key] + val for key, val in req_extra.items()})
    tot = {a: sum(REQ[a, k] for k in SEDES) for a in AREAS}
    meta = {i: tot[D.at[i, "area"]] / D[D.area == D.at[i, "area"]].hmax.sum() * D.at[i, "hmax"] for i in D.index}
    m = pulp.LpProblem("carga_docente_relajacion_lineal", pulp.LpMinimize)
    h = {(i, k): pulp.LpVariable(f"h_{i}_{k}", lowBound=0) for i in D.index for k in SEDES}
    u = {i: pulp.LpVariable(f"u_{i}", lowBound=0) for i in D.index}
    v = {i: pulp.LpVariable(f"v_{i}", lowBound=0) for i in D.index}
    m += (pulp.lpSum(tau(D.at[i, "sede_base"], k) * h[i, k] for (i, k) in h)
          + LAMBDA * pulp.lpSum(u[i] + v[i] for i in D.index)), "tiempo_muerto_equivalente"
    for a in AREAS:
        for k in SEDES:
            m += pulp.lpSum(h[i, k] for i in D.index[D.area == a]) == REQ[a, k], f"cobertura_{a}_{k}"
    for i in D.index:
        carga = pulp.lpSum(h[i, k] for k in SEDES)
        m += carga <= D.at[i, "hmax"], f"jornada_max_{i}"
        m += carga >= D.at[i, "hmin"], f"jornada_min_{i}"
        m += carga - u[i] <= meta[i], f"equidad_sup_{i}"
        m += carga + v[i] >= meta[i], f"equidad_inf_{i}"
        m += pulp.lpSum(h[i, k] for k in SEDES if k != D.at[i, "sede_base"]) <= D.at[i, "itin_max"], f"itinerancia_{i}"
    for k in SEDES:
        m += (pulp.lpSum(h[i, kk] for (i, kk) in h if kk == k)
              + OTRAS_H * int(SECCIONES[k].iloc[:5].sum()) <= AULAS[k] * BLOQUES), f"aulas_{k}"
    return m, D, h, u, v, REQ, meta