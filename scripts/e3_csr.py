#!/usr/bin/env python3
"""E3: cabeça esparsa CSRv2 treinada sobre os embeddings congelados, com validação cruzada por identidade no LFW.

[código próprio]

As identidades do LFW (todas, inclusive as de foto única) são divididas em K grupos. Em cada rodada, a cabeça é
treinada só com as identidades dos outros K-1 grupos e avaliada no grupo restante com o mesmo protocolo de
conjunto aberto do E2 (galeria = 1ª foto, genuínas = demais fotos, impostoras = identidades de foto única).
Nenhuma pessoa avaliada é vista no treino.

No mesmo grupo de avaliação, para comparar com o mesmo orçamento de bytes, rodam também:
  float32 (linha de base), int8, TurboQuant-mse (cosseno) e PCA-d em int8 (compressão linear aprendida, à la MRL).

--extra junta ao treino de cada rodada outra base de embeddings da placa sem pessoas em comum com o LFW
(ex.: placa_digiface, rostos sintéticos). A cabeça é pontuada de duas formas: "z" (cosseno entre códigos
esparsos) e "rec" (consulta em precisão cheia contra a galeria reconstruída pelo decodificador).

Uso: .venv/bin/python scripts/e3_csr.py --emb placa_mbf [--folds 5] [--passos 3000] [--ks 4,8,16,32]
     [--extra placa_digiface] [--beta 0]
Saída: resultados/e3_<emb>.csv e .md
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import csr as C  # noqa: E402
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


def pca_int8(x_treino, d_alvo):
    media = x_treino.mean(0)
    _, _, vt = np.linalg.svd(x_treino - media, full_matrices=False)
    base = vt[:d_alvo]
    return lambda x: T.int8_por_vetor((x - media) @ base.T)


def medir(G, Qg, Qi, sp, t_ref):
    G, Qg, Qi = T.normalizar(G), T.normalizar(Qg), T.normalizar(Qi)
    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    return P.avaliar(sg, ig, si, sp, t_ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="placa_mbf")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--passos", type=int, default=3000)
    ap.add_argument("--ks", default="4,8,16,32")
    ap.add_argument("--h", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--extra", default="", help="base extra de treino (sem pessoas do LFW)")
    ap.add_argument("--beta", type=float, default=0.0, help="peso da contrastiva supervisionada")
    ap.add_argument("--tag", default="", help="sufixo dos arquivos de saída (não sobrescreve outras rodadas)")
    ap.add_argument("--sem-referencias", action="store_true", help="pula float32/int8/TQ/PCA (só a CSR)")
    args = ap.parse_args()
    ks = [int(k) for k in args.ks.split(",")]

    d = np.load(RAIZ / "dados" / "embeddings" / f"{args.emb}.npz")
    emb, nomes, fotos = T.normalizar(d["emb"].astype(np.float64)), d["nome"], d["foto"]
    dim = emb.shape[1]
    X_extra = y_extra = None
    if args.extra:
        de = np.load(RAIZ / "dados" / "embeddings" / f"{args.extra}.npz")
        X_extra, y_extra = T.normalizar(de["emb"].astype(np.float64)), np.array(["x_" + n for n in de["nome"]])
        print(f"base extra {args.extra}: {len(X_extra)} embeddings, {len(np.unique(y_extra))} identidades")
    ids = np.unique(nomes)
    rng = np.random.default_rng(0)
    grupo_de = dict(zip(rng.permutation(ids), np.arange(len(ids)) % args.folds))
    grupo = np.array([grupo_de[n] for n in nomes])

    linhas = []
    t0 = time.time()
    for f in range(args.folds):
        tr, te = grupo != f, grupo == f
        sp = P.montar_split(nomes[te], fotos[te])
        E = emb[te]
        G, Qg, Qi = E[sp.galeria], E[sp.genuinas], E[sp.impostoras]
        base = medir(G, Qg, Qi, sp, np.inf)
        t_ref = base.t_fpir1
        print(f"grupo {f}: treino {tr.sum()} fotos | avaliação: galeria {len(G)}, genuínas {len(Qg)}, "
              f"impostoras {len(Qi)} | float32 DIR@1% {base.dir_fpir1:.4f} (t {t_ref:.4f})", flush=True)

        def registrar(nome, nbytes, Gq, Qgq, Qiq):
            r = medir(Gq, Qgq, Qiq, sp, t_ref)
            linhas.append({"grupo": f, "esquema": nome, "bytes": nbytes, **vars(r), "t_ref": t_ref})
            print(f"  {nome:14s} {nbytes:5d} B: DIR@1% {r.dir_fpir1:.4f} | rank-1 {r.rank1:.4f} | "
                  f"Δt {r.t_fpir1 - t_ref:+.4f} | FPIR@t_ref {r.fpir_t:.4f}", flush=True)

        registrar("float32", 4 * dim, G, Qg, Qi)
        if not args.sem_referencias:
            registrar("int8", dim + 2, T.int8_por_vetor(G), Qg, Qi)
            for b in (1, 2, 3, 4):
                tq = T.TurboQuant(dim, b, "mse", seed=f)
                registrar(f"TQ-mse-{b}b", tq.bytes_por_vetor(), tq.reconstruir(G), Qg, Qi)
            for dp in (16, 32, 64, 128):
                proj = pca_int8(emb[tr], dp)
                registrar(f"PCA-{dp}", dp + 2, proj(G), proj(Qg), proj(Qi))
        for k in ks:
            print(f"  treinando CSR k={k} ...", flush=True)
            Xt, yt = emb[tr], nomes[tr]
            if X_extra is not None:
                Xt, yt = np.concatenate([Xt, X_extra]), np.concatenate([yt, y_extra])
            m = C.treinar(Xt.astype(np.float32), yt, k, h=args.h, passos=args.passos, beta_supcon=args.beta,
                          seed=f, device=args.device, log=print)
            cod = lambda x: C.codigos_int8(m, x.astype(np.float32), k, args.device)  # noqa: E731
            zG = cod(G)
            nb = C.bytes_por_vetor(k, args.h)
            registrar(f"CSR-k{k} z", nb, zG, cod(Qg), cod(Qi))
            import torch
            with torch.no_grad():
                xG = m.decodificar(torch.tensor(zG, dtype=torch.float32)).numpy().astype(np.float64)
            registrar(f"CSR-k{k} rec", nb, xG, Qg, Qi)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)

    out = RAIZ / "resultados" / f"e3_{args.emb}{'_' + args.tag if args.tag else ''}"
    with open(f"{out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    nomes_esq = list(dict.fromkeys(l["esquema"] for l in linhas))
    with open(f"{out}.md", "w") as fh:
        fh.write(f"# E3 — {args.emb}: CSRv2 x TurboQuant x PCA ({args.folds} grupos por identidade, média ± desvio)\n\n")
        fh.write("| Esquema | Bytes | DIR@FPIR1% | Rank-1 | Δt@FPIR1% | FPIR@t_ref |\n|---|---|---|---|---|---|\n")
        for n in nomes_esq:
            ls = [l for l in linhas if l["esquema"] == n]
            mm = lambda c: (np.mean([l[c] for l in ls]), np.std([l[c] for l in ls]))  # noqa: E731
            dr, rk = mm("dir_fpir1"), mm("rank1")
            dt = np.mean([l["t_fpir1"] - l["t_ref"] for l in ls])
            fp = mm("fpir_t")
            fh.write(f"| {n} | {ls[0]['bytes']} | {dr[0]:.4f} ± {dr[1]:.4f} | {rk[0]:.4f} | {dt:+.4f} | {fp[0]:.4f} |\n")
    print(open(f"{out}.md").read())


if __name__ == "__main__":
    sys.exit(main())
