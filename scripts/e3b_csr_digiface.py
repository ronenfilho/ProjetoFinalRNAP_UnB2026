#!/usr/bin/env python3
"""E3b: cabeça esparsa CSR treinada numa base externa (DigiFace-1M, rostos sintéticos) e avaliada no LFW inteiro.

[código próprio]

Motivação: no E3 com validação cruzada só no LFW, a cabeça sofria por falta de dados (erro de reconstrução de 0,25
no treino contra 0,50-0,59 em pessoas novas). Aqui ela aprende com dezenas de milhares de embeddings da própria
placa extraídos da DigiFace, que não tem nenhuma pessoa em comum com o LFW, e é avaliada exatamente no protocolo do
E2 (galeria/genuínas/impostoras do LFW inteiro), comparável linha a linha com o TurboQuant.

Duas formas de pontuar com o código esparso z da galeria:
  z   = cosseno entre códigos esparsos (consulta também codificada), como no CSR original
  rec = consulta em precisão cheia contra a galeria reconstruída pelo decodificador (busca assimétrica, como no E2)

Uso: .venv/bin/python scripts/e3b_csr_digiface.py [--treino placa_digiface] [--ks 8,16,32,64] [--betas 0,0.1]
Saída: resultados/e3b_<treino>.csv e .md
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import csr as C  # noqa: E402
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treino", default="placa_digiface")
    ap.add_argument("--avaliacao", default="placa_mbf")
    ap.add_argument("--ks", default="8,16,32,64")
    ap.add_argument("--betas", default="0,0.1")
    ap.add_argument("--h", type=int, default=2048)
    ap.add_argument("--passos", type=int, default=10000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]
    betas = [float(b) for b in args.betas.split(",")]

    tr = np.load(RAIZ / "dados" / "embeddings" / f"{args.treino}.npz")
    Xtr, ytr = T.normalizar(tr["emb"].astype(np.float64)).astype(np.float32), tr["nome"]
    ev = np.load(RAIZ / "dados" / "embeddings" / f"{args.avaliacao}.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    print(f"treino {args.treino}: {len(Xtr)} embeddings, {len(np.unique(ytr))} identidades | "
          f"avaliação {args.avaliacao}: galeria {len(G)}, genuínas {len(Qg)}, impostoras {len(Qi)}")

    def medir(Gq, Qgq, Qiq, t_ref):
        Gq, Qgq, Qiq = T.normalizar(Gq), T.normalizar(Qgq), T.normalizar(Qiq)
        sg, ig = P.top1(Qgq, Gq)
        si, _ = P.top1(Qiq, Gq)
        return P.avaliar(sg, ig, si, sp, t_ref)

    t_ref = medir(G, Qg, Qi, np.inf).t_fpir1
    linhas = []

    def registrar(nome, nbytes, r, extra=None):
        linhas.append({"esquema": nome, "bytes": nbytes, **vars(r), "t_ref": t_ref, **(extra or {})})
        print(f"  {nome:22s} {nbytes:5d} B: DIR@1% {r.dir_fpir1:.4f} | rank-1 {r.rank1:.4f} | "
              f"Δt {r.t_fpir1 - t_ref:+.4f} | FPIR@t_ref {r.fpir_t:.4f}"
              + (f" | errRel {extra['err_rel']:.3f}" if extra else ""), flush=True)

    registrar("float32", 2048, medir(G, Qg, Qi, t_ref))
    for b in (1, 2):
        tq = T.TurboQuant(emb.shape[1], b, "mse")
        registrar(f"TQ-mse-{b}b (cos)", tq.bytes_por_vetor(), medir(tq.reconstruir(G), Qg, Qi, t_ref))

    t0 = time.time()
    for beta in betas:
        for k in ks:
            print(f"treinando CSR k={k} beta_supcon={beta} ...", flush=True)
            m = C.treinar(Xtr, ytr, k, h=args.h, passos=args.passos, beta_supcon=beta, seed=0,
                          device=args.device, log=print)
            with torch.no_grad():
                enc = lambda x: torch.tensor(  # noqa: E731
                    C.codigos_int8(m, x.astype(np.float32), k, args.device), dtype=torch.float32)
                zG, zQg, zQi = enc(G), enc(Qg), enc(Qi)
                xG = m.decodificar(zG).numpy().astype(np.float64)
            err = float(np.mean(np.sum((T.normalizar(xG) - G) ** 2, axis=1)))
            nb = C.bytes_por_vetor(k, args.h)
            extra = {"k": k, "beta": beta, "err_rel": err}
            registrar(f"CSR-k{k}-b{beta} z", nb, medir(zG.numpy(), zQg.numpy(), zQi.numpy(), t_ref), extra)
            registrar(f"CSR-k{k}-b{beta} rec", nb, medir(xG, Qg, Qi, t_ref), extra)
            print(f"  ({time.time() - t0:.0f} s)", flush=True)

    out = RAIZ / "resultados" / f"e3b_{args.treino}"
    campos = sorted({c for l in linhas for c in l}, key=lambda c: list(linhas[-1]).index(c) if c in linhas[-1] else 99)
    with open(f"{out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)
    with open(f"{out}.md", "w") as fh:
        fh.write(f"# E3b — CSR treinada em {args.treino}, avaliada em {args.avaliacao} (t_ref = {t_ref:.4f})\n\n")
        fh.write("| Esquema | Bytes | DIR@FPIR1% | Rank-1 | Δt@FPIR1% | FPIR@t_ref | Erro rel. |\n|---|---|---|---|---|---|---|\n")
        for l in linhas:
            fh.write(f"| {l['esquema']} | {l['bytes']} | {l['dir_fpir1']:.4f} | {l['rank1']:.4f} | "
                     f"{l['t_fpir1'] - t_ref:+.4f} | {l['fpir_t']:.4f} | {l.get('err_rel', float('nan')):.3f} |\n")
    print(f"-> {out}.csv / .md")


if __name__ == "__main__":
    sys.exit(main())
