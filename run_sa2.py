import json, time, numpy as np
from instancias import instancias
from meta import Instancia, recocido
I=instancias(); out=[]
for n,(D,R,fac) in I.items():
    inst=Instancia(D,R,fac=fac)
    for s in range(30):
        t=time.time(); x,f=recocido(inst,np.random.default_rng(s),10000,t0_frac=0.01); out.append((n,"SA",s,float(f),time.time()-t))
    print(n,flush=True)
json.dump(out,open("res_sa001.json","w"))
