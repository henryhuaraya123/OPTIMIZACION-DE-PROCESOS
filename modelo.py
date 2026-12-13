import os, time
from datos import *
os.environ["PATH"]=os.path.abspath(os.path.join(os.path.dirname(__file__),"bin"))+os.pathsep+os.environ["PATH"]
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition
DIAS=["Lun","Mar","Mie","Jue","Vie"]; BD=8; HMIN_VIAJE=3
RT={("Juliaca","Puno"):1.67,("Puno","Ilave"):2.00,("Juliaca","Ilave"):3.67}
def rt(a,b): return 0.0 if a==b else RT.get((a,b),RT.get((b,a)))
def construir_entero(D=None, entero=True, simetria=True, REQ=None, eps=None, objetivo='suma', fac=1.0):
    D=docentes() if D is None else D
    REQ=REQ or {(a,k):requerimiento(a,k) for a in AREAS for k in SEDES}
    tot={a:sum(REQ[a,k] for k in SEDES) for a in AREAS}
    meta={i:tot[D.at[i,"area"]]/D[D.area==D.at[i,"area"]].hmax.sum()*D.at[i,"hmax"] for i in D.index}
    IK=[(i,k) for i in D.index for k in SEDES if k==D.at[i,"sede_base"] or D.at[i,"itin_max"]>0]
    m=pyo.ConcreteModel()
    m.IKS=pyo.Set(initialize=[(i,k,s) for (i,k) in IK for s in DIAS], dimen=3)
    m.VIAJE=pyo.Set(initialize=[(i,k,s) for (i,k,s) in m.IKS if k!=D.at[i,"sede_base"]], dimen=3)
    m.d=pyo.Var(m.IKS, domain=pyo.NonNegativeIntegers if entero else pyo.NonNegativeReals, bounds=(0,BD))
    m.z=pyo.Var(m.IKS, domain=pyo.Binary if entero else pyo.UnitInterval)
    m.u=pyo.Var(D.index, domain=pyo.NonNegativeReals); m.v=pyo.Var(D.index, domain=pyo.NonNegativeReals)
    m.f1=pyo.Expression(expr=sum(fac*rt(D.at[i,"sede_base"],k)*m.z[i,k,s] for (i,k,s) in m.VIAJE))
    m.f2=pyo.Expression(expr=sum(m.u[i]+m.v[i] for i in D.index))
    if objetivo=='suma': m.obj=pyo.Objective(expr=m.f1+LAMBDA*m.f2)
    elif objetivo=='viaje': m.obj=pyo.Objective(expr=m.f1+1e-4*m.f2)
    else: m.obj=pyo.Objective(expr=m.f2+1e-4*m.f1)
    if eps is not None:
        if objetivo=='viaje': m.eps=pyo.Constraint(expr=m.f2<=eps)
        else: m.eps=pyo.Constraint(expr=m.f1<=eps)
    m.cobertura=pyo.Constraint([(a,k) for a in AREAS for k in SEDES], rule=lambda m,a,k:
        sum(m.d[i,kk,s] for (i,kk,s) in m.IKS if kk==k and D.at[i,"area"]==a)==REQ[a,k])
    m.una_sede=pyo.Constraint(D.index, DIAS, rule=lambda m,i,s: sum(m.z[i,k,s] for k in SEDES if (i,k,s) in m.IKS)<=1)
    m.activa=pyo.Constraint(m.IKS, rule=lambda m,i,k,s: m.d[i,k,s]<=BD*m.z[i,k,s])
    m.min_viaje=pyo.Constraint(m.VIAJE, rule=lambda m,i,k,s: m.d[i,k,s]>=HMIN_VIAJE*m.z[i,k,s])
    carga=lambda m,i: sum(m.d[i,k,s] for (ii,k,s) in m.IKS if ii==i)
    m.jmax=pyo.Constraint(D.index, rule=lambda m,i: carga(m,i)<=D.at[i,"hmax"])
    m.jmin=pyo.Constraint(D.index, rule=lambda m,i: carga(m,i)>=D.at[i,"hmin"])
    m.eq_sup=pyo.Constraint(D.index, rule=lambda m,i: carga(m,i)-m.u[i]<=meta[i])
    m.eq_inf=pyo.Constraint(D.index, rule=lambda m,i: carga(m,i)+m.v[i]>=meta[i])
    m.itin=pyo.Constraint([i for i in D.index if D.at[i,"itin_max"]>0], rule=lambda m,i:
        sum(m.d[i,k,s] for (ii,k,s) in m.VIAJE if ii==i)<=D.at[i,"itin_max"])
    m.aulas=pyo.Constraint(SEDES, rule=lambda m,k:
        sum(m.d[i,kk,ss] for (i,kk,ss) in m.IKS if kk==k)+OTRAS_H*int(SECCIONES[k].iloc[:5].sum())<=AULAS[k]*BD*len(DIAS))
    if simetria:
        viajeros=sorted({i for (i,k,s) in m.VIAJE})
        fuera=lambda m,i,s: sum(m.z[i,k,s] for k in SEDES if (i,k,s) in m.VIAJE)
        m.simetria=pyo.Constraint(viajeros, DIAS[:-1], rule=lambda m,i,s: fuera(m,i,s)>=fuera(m,i,DIAS[DIAS.index(s)+1]))
    return m, D