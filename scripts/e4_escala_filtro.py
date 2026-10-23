#!/usr/bin/env python3
"""E4: escala da galeria e pré-filtro por teste de ângulo (KS2) no espaço de embeddings da placa.

[código próprio]

(a) Escala: a galeria do LFW (1.665 identidades) cresce com distratores da DigiFace extraídos na mesma placa
    (pessoas que nunca são consultadas), de N = 1.665 até ~24 mil cadastros. Para cada compressão, mede-se o falso
    aceite e o DIR no limiar fixo do float32 (t_ref, calibrado em N = 1.665), e o DIR depois de recalibrar.
    Testa a hipótese do E2: o TurboQuant-prod (não enviesado, mas com mais variância) piora mais com N, porque
    o máximo sobre a galeria cresce com a variância (efeito de valor extremo).

(b) Pré-filtro na maior galeria: estimativa barata (KS2 ou SimHash, com os mesmos bytes) descarta cadastros
    abaixo de um limiar relaxado tau; os sobreviventes passam pela comparação exata. tau é calibrado na metade A
    das consultas para manter 99% dos pares com similaridade exata >= t_ref, e avaliado na metade B.
    Mede-se: fração da galeria descartada, DIR/FPIR finais contra a busca exaustiva, e bytes lidos por cadastro.

Uso: .venv/bin/python scripts/e4_escala_filtro.py
Saída: resultados/e4_escala.csv/.md e resultados/e4_filtro.csv/.md
"""

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import ks2 as K  # noqa: E402
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


def salvar(nome, linhas, titulo, colunas):
    out = RAIZ / "resultados" / nome
    with open(f"{out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    with open(f"{out}.md", "w") as fh:
        fh.write(f"# {titulo}\n\n| " + " | ".join(colunas) + " |\n|" + "---|" * len(colunas) + "\n")
        for l in linhas:
            fh.write("| " + " | ".join(f"{l[c]:.4f}" if isinstance(l[c], float) else str(l[c]) for c in colunas) + " |\n")
    print(open(f"{out}.md").read())


def main():
    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    D = T.normalizar(np.load(RAIZ / "dados" / "embeddings" / "placa_digiface.npz")["emb"].astype(np.float64))
    D = D[np.random.default_rng(0).permutation(len(D))]
    dim = emb.shape[1]
    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    t_ref = P.avaliar(sg, ig, si, sp, np.inf).t_fpir1
    print(f"galeria LFW {len(G)}, distratores {len(D)}, genuínas {len(Qg)}, impostoras {len(Qi)} | t_ref {t_ref:.4f}")

    # ---------------- (a) escala ----------------
    esquemas = [("float32", lambda x: x, False),
                ("TQ-mse-1b cos", lambda x: T.TurboQuant(dim, 1, "mse").reconstruir(x), True),
                ("TQ-mse-2b cos", lambda x: T.TurboQuant(dim, 2, "mse").reconstruir(x), True),
                ("TQ-mse-4b cos", lambda x: T.TurboQuant(dim, 4, "mse").reconstruir(x), True),
                ("TQ-prod-1b ip", lambda x: T.TurboQuant(dim, 1, "prod").reconstruir(x), False),
                ("TQ-prod-2b ip", lambda x: T.TurboQuant(dim, 2, "prod").reconstruir(x), False)]
    tamanhos = [len(G), 5000, 10000, len(G) + len(D)]
    linhas = []
    for nome, f, renorm in esquemas:
        GD = f(np.concatenate([G, D]))
        if renorm:
            GD = T.normalizar(GD)
        for n in tamanhos:
            gal = GD[:n]
            ids = np.concatenate([sp.id_galeria, np.array(["__distrator__"] * (n - len(G)))])
            spn = replace(sp, id_galeria=ids)
            sg, ig = P.top1(Qg, gal)
            si, _ = P.top1(Qi, gal)
            r = P.avaliar(sg, ig, si, spn, t_ref)
            linhas.append({"esquema": nome, "N": n, "fpir_t": r.fpir_t, "dir_t": r.dir_t,
                           "dir_fpir1": r.dir_fpir1, "t_fpir1": r.t_fpir1, "rank1": r.rank1})
            print(f"  {nome:14s} N={n:6d}: FPIR@t_ref {r.fpir_t:.4f} | DIR@t_ref {r.dir_t:.4f} | "
                  f"DIR@1% {r.dir_fpir1:.4f} (t {r.t_fpir1:.4f})", flush=True)
    salvar("e4_escala", linhas, f"E4a — falso aceite e DIR x tamanho da galeria (t_ref = {t_ref:.4f}, distratores DigiFace)",
           ["esquema", "N", "fpir_t", "dir_t", "dir_fpir1", "t_fpir1", "rank1"])

    # ---------------- (b) pré-filtro ----------------
    gal = np.concatenate([G, D])
    ids = np.concatenate([sp.id_galeria, np.array(["__distrator__"] * len(D))])
    rng = np.random.default_rng(1)
    qg = rng.permutation(len(Qg))[:3000]
    qi = rng.permutation(len(Qi))[:3000]
    Q = np.concatenate([Qg[qg], Qi[qi]])
    eh_gen = np.r_[np.ones(len(qg), bool), np.zeros(len(qi), bool)]
    id_q = np.concatenate([sp.id_genuinas[qg], np.array(["__impostor__"] * len(qi))])
    metade_a = rng.random(len(Q)) < 0.5
    exato = Q @ gal.T                                   # [nq, N] similaridade exata

    def decidir(sims, cand):
        s = np.where(cand, sims, -np.inf)
        j = s.argmax(1)
        top = s[np.arange(len(s)), j]
        aceito = top >= t_ref
        correto = ids[j] == id_q
        return aceito, correto

    def metricas(aceito, correto, sel):
        g, i = sel & eh_gen, sel & ~eh_gen
        return float((aceito & correto)[g].mean()), float(aceito[i].mean())

    dir_ex, fpir_ex = metricas(*decidir(exato, np.ones_like(exato, bool)), ~metade_a)
    print(f"busca exaustiva (metade B): DIR@t_ref {dir_ex:.4f} | FPIR@t_ref {fpir_ex:.4f}")
    filtros = [("KS2-pol L32 m256", K.KS2(dim, 32, 256, "pol")),
               ("KS2-sym L32 m256", K.KS2(dim, 32, 256, "sym")),
               ("KS2-pol L64 m256", K.KS2(dim, 64, 256, "pol")),
               ("SimHash 256b", K.SimHash(dim, 256)),
               ("SimHash 512b", K.SimHash(dim, 512))]
    linhas = []
    positivos = exato >= t_ref
    for nome, flt in filtros:
        t0 = time.time()
        if isinstance(flt, K.KS2):
            idx, A = flt.indexar(gal)
            est = flt.estimar(Q, idx, A)
            ops = f"{flt.L} consultas + 1 div"
        else:
            cod = flt.indexar(gal)
            est = flt.estimar(Q, cod)
            ops = f"{flt.bits // 32} XOR+popcount (32 b)"
        # tau: maior limiar que mantém 99% dos pares positivos da metade A
        tau = float(np.quantile(est[metade_a][positivos[metade_a]], 0.01))
        cand = est >= tau
        aceito, correto = decidir(exato, cand)
        dir_f, fpir_f = metricas(aceito, correto, ~metade_a)
        frac = float(cand[~metade_a].mean())
        rec = float(cand[~metade_a][positivos[~metade_a]].mean())
        nb = flt.bytes_por_vetor()
        # bytes lidos por consulta, por cadastro: código de todos + vetor int8 (514 B) dos sobreviventes
        lidos = nb + frac * 514
        linhas.append({"filtro": nome, "bytes_codigo": nb, "tau": tau, "sobreviventes": frac,
                       "descartados": 1 - frac, "recall_pares": rec, "dir_t": dir_f, "fpir_t": fpir_f,
                       "bytes_lidos_por_cadastro": lidos, "operacoes_por_cadastro": ops,
                       "J": float(flt.J) if isinstance(flt, K.KS2) and flt.J else float("nan")})
        print(f"  {nome:18s} {nb:3d} B: descarta {1 - frac:.4f} | recall pares {rec:.4f} | DIR {dir_f:.4f} "
              f"(exaustivo {dir_ex:.4f}) | FPIR {fpir_f:.4f} | lidos {lidos:.1f} B/cadastro ({time.time() - t0:.0f} s)",
              flush=True)
    linhas.append({"filtro": "exaustivo int8", "bytes_codigo": 514, "tau": float("nan"), "sobreviventes": 1.0,
                   "descartados": 0.0, "recall_pares": 1.0, "dir_t": dir_ex, "fpir_t": fpir_ex,
                   "bytes_lidos_por_cadastro": 514.0, "operacoes_por_cadastro": "512 MAC", "J": float("nan")})
    salvar("e4_filtro", linhas, f"E4b — pré-filtro na galeria de {len(gal)} cadastros (metade B das consultas)",
           ["filtro", "bytes_codigo", "descartados", "recall_pares", "dir_t", "fpir_t",
            "bytes_lidos_por_cadastro", "operacoes_por_cadastro"])


if __name__ == "__main__":
    sys.exit(main())
