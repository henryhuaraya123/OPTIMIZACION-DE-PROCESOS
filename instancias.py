from datos import *
def req_con(secc):
    return {(a,k): int(sum(secc[k][:5])*HORAS.at[a,"Secundaria (1°–5°)"]+secc[k][5]*HORAS.at[a,"Preuniversitario"]) for a in AREAS for k in SEDES}
def instancias():
    base={k: list(SECCIONES[k]) for k in SEDES}
    I={}
    I["I1 Base"]=(docentes(), req_con(base), 1.0)
    exp=dict(base); exp["Ilave"]=[4,3,2,2,2,1]
    D2=docentes(); D2.loc["COM11","itin_max"]=12   # un docente de Comunicación de Puno más acepta viajar
    I["I2 Expansión de Ilave"]=(D2, req_con(exp), 1.0)
    D3=docentes(); D3.loc["COM20"]=dict(area="Comunicación",sede_base="Ilave",contrato="TC",hmin=20,hmax=30,itin_max=0)
    I["I3 Contratación en Ilave"]=(D3, req_con(base), 1.0)
    I["I4 Temporada de lluvias"]=(docentes(), req_con(base), 1.3)   # traslados 30 % más largos
    return I
