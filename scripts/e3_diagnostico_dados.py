#!/usr/bin/env python3
"""E3, primeira rodada (só LFW, grupo 0 de 5): erro de reconstrução no treino x teste (falta de dados) e espectro do PCA. [código próprio]"""
import sys
from pathlib import Path
import numpy as np, torch
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from rnap import csr as C, turboquant as T
d=np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
emb,nomes=T.normalizar(d["emb"].astype(np.float64)),d["nome"]
ids=np.unique(nomes); rng=np.random.default_rng(0)
g=dict(zip(rng.permutation(ids),np.arange(len(ids))%5)); grupo=np.array([g[n] for n in nomes])
Xtr,Xte=emb[grupo!=0],emb[grupo==0]
# espectro: quanta energia os componentes principais explicam (isotropia)
s=np.linalg.svd(Xtr-Xtr.mean(0),compute_uv=False)**2; c=np.cumsum(s)/s.sum()
print("PCA energia acumulada: 32->%.2f 64->%.2f 128->%.2f 256->%.2f"%(c[31],c[63],c[127],c[255]))
tq=T.TurboQuant(512,1,"mse"); print("TQ-1b errRel teste: %.3f"%np.mean(np.sum((tq.reconstruir(Xte)-Xte)**2,1)))
for h,passos in ((2048,3000),(2048,10000),(512,10000)):
  for k in (8,32):
    m=C.treinar(Xtr.astype(np.float32),nomes[grupo!=0],k,h=h,passos=passos,beta_supcon=0.0,seed=0)
    with torch.no_grad():
        er=lambda X: np.mean(np.sum((m.decodificar(m.codificar(torch.tensor(X,dtype=torch.float32),k)).numpy()-X)**2,1))
        print(f"h={h} passos={passos} k={k}: errRel treino {er(Xtr):.3f} | teste {er(Xte):.3f}",flush=True)
