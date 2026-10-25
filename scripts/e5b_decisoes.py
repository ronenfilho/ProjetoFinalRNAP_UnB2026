#!/usr/bin/env python3
"""E5b: concordância de DECISÃO (aceitar + identidade, no limiar t_ref) entre a busca com filtro KS2 rodada na placa e a
varredura exaustiva TurboQuant 4 bits. Reconstrói as mesmas consultas de e5b_pipeline_placa.py (mesmas sementes).
[código próprio]"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

r = json.loads((RAIZ / "resultados" / "e5b_placa.json").read_text())
res, L = r["resumo"], r["consultas"]
ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
sp = P.montar_split(nomes, fotos)
G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
D = T.normalizar(np.load(RAIZ / "dados" / "embeddings" / "placa_digiface.npz")["emb"].astype(np.float64))
D = D[np.random.default_rng(0).permutation(len(D))][:res["n"] - len(G)]
gal = np.concatenate([G, D])
tq = T.TurboQuant(512, 4, "mse")
Gq = T.normalizar(tq.reconstruir(gal))
rng = np.random.default_rng(1)
ig = rng.permutation(len(Qg))[:1500]
ii = rng.permutation(len(Qi))[:1500]
Q = np.concatenate([Qg[ig], Qi[ii]])
genuina = np.r_[np.ones(1500, bool), np.zeros(1500, bool)]
a = rng.random(len(Q)) < 0.5
QB, genB = Q[~a], genuina[~a]
sel = rng.permutation(len(QB))[:len(L)]
QB, genB = QB[sel], genB[sel]
t = res["t_ref"]
iguais, aceitos_ex, aceitos_f = 0, 0, 0
for q, l in zip(QB, L):
    s = Gq @ q
    j = int(s.argmax())
    assert j == l["top1_exaustivo"]
    dec_ex = j if s[j] >= t else -1
    dec_f = l["top1_placa"] if (l["top1_placa"] >= 0 and l["sim_placa"] >= t) else -1
    iguais += dec_ex == dec_f
    aceitos_ex += dec_ex >= 0
    aceitos_f += dec_f >= 0
out = {"decisao_igual": iguais / len(L), "aceitos_exaustivo": aceitos_ex, "aceitos_filtro": aceitos_f,
       "consultas": len(L), "genuinas": int(genB.sum()), "impostoras": int((~genB).sum())}
print(out)
(RAIZ / "resultados" / "e5b_decisoes.json").write_text(json.dumps(out, indent=1))
with open(RAIZ / "resultados" / "e5b_placa.md", "a") as fh:
    fh.write(f"\n## Concordância de decisão (aceitar + identidade, limiar t_ref = {t:.4f})\n\n"
             f"- decisão com filtro KS2 = decisão da varredura exaustiva TQ-4b: {100 * out['decisao_igual']:.1f}% "
             f"de {len(L)} consultas ({out['genuinas']} genuínas, {out['impostoras']} impostoras)\n"
             f"- aceitos: {aceitos_f} com filtro x {aceitos_ex} na exaustiva\n"
             f"- o \"top-1 igual ao exaustivo\" mais baixo vem das consultas em que o filtro não deixa ninguém passar "
             f"(rejeição direta), nas quais o top-1 exaustivo também ficaria abaixo do limiar\n")
