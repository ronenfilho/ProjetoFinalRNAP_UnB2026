#!/usr/bin/env python3
"""E3, primeira rodada (só LFW, grupo 0 de 5): diagnóstico da cabeça CSR — pontuação z x rec e peso da SupCon. [código próprio]"""
import sys
from pathlib import Path
import numpy as np, torch
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from rnap import csr as C, protocolo as P, turboquant as T
d=np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
emb,nomes,fotos=T.normalizar(d["emb"].astype(np.float64)),d["nome"],d["foto"]
ids=np.unique(nomes); rng=np.random.default_rng(0)
g=dict(zip(rng.permutation(ids),np.arange(len(ids))%5)); grupo=np.array([g[n] for n in nomes])
tr,te=grupo!=0,grupo==0
sp=P.montar_split(nomes[te],fotos[te]); E=emb[te]; G,Qg,Qi=E[sp.galeria],E[sp.genuinas],E[sp.impostoras]
def med(Gq,Qgq,Qiq,t=np.inf):
    Gq,Qgq,Qiq=map(T.normalizar,(Gq,Qgq,Qiq)); sg,ig=P.top1(Qgq,Gq); si,_=P.top1(Qiq,Gq); return P.avaliar(sg,ig,si,sp,t)
b=med(G,Qg,Qi); print("float32", b.linha())
for beta in (0.0, 0.1, 1.0):
  for k in (8,32):
    m=C.treinar(emb[tr].astype(np.float32),nomes[tr],k,passos=3000,beta_supcon=beta,seed=0)
    with torch.no_grad():
        enc=lambda x: m.codificar(torch.tensor(x,dtype=torch.float32),k)
        zG,zQg,zQi=enc(G),enc(Qg),enc(Qi)
        xG=m.decodificar(zG).numpy()
    r1=med(zG.numpy(),zQg.numpy(),zQi.numpy()); r2=med(xG,Qg,Qi)
    rel=np.mean(np.sum((xG-G)**2,1))
    print(f"beta={beta} k={k} errRel={rel:.3f} | z-cos: DIR@1% {r1.dir_fpir1:.4f} rank1 {r1.rank1:.4f} | assim(rec): DIR@1% {r2.dir_fpir1:.4f} rank1 {r2.rank1:.4f}", flush=True)
