#!/usr/bin/env python3
"""Figuras do E3, E4 e E5 para o artigo e os slides.

[código próprio]

  fig_e3_dir_bytes:  DIR@FPIR1% (média ± desvio dos 5 grupos) x bytes por cadastro, escala log (TQ-mse, PCA int8, CSR rec).
  fig_e3_delta_t:    deslocamento do limiar Δt = t(FPIR 1%) − t_ref do float32 (média ± desvio dos 5 grupos) x bytes,
                     com CSR rec e CSR z separados: quanto o limiar de operação precisa mudar ao trocar o formato.
  fig_e4_fpir_n:     falso aceite no limiar fixo x tamanho da galeria N (escala log), meta de 1%.
  fig_e4_filtro:     bytes lidos por cadastro de cada pré-filtro na galeria de 24.287, com recall dos pares e fração
                     descartada; linha da busca exaustiva int8.
  fig_e5_capacidade: cadastros que cabem na PSRAM livre por formato, com o ganho sobre o float32.
  fig_e5_tempo:      tempo de varredura por cadastro (µs) por formato, medido no ESP32-S3 com N = 1.000.

Mesma paleta e estilo de scripts/figuras_e2.py: azul, laranja, verde-água em ordem fixa (validada com o
scripts/validate_palette.js da skill dataviz); cinza de texto para referências; família pela cor e bits pelo
marcador/traço, com rótulos diretos como codificação secundária.

Uso: .venv/bin/python scripts/figuras_e3_e4_e5.py
"""

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
OUT = RES / "figuras"
AZUL, LARANJA, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXTO, TEXTO2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"
TRACO = (0, (4, 3))


def br(v, casas=1):
    """Número com vírgula decimal e ponto de milhar."""
    s = f"{v:,.{casas}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
MILHAR = FuncFormatter(lambda v, _: br(v, 0))


def estilo(ax, grade="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, labelsize=8)
    ax.grid(True, axis=grade, color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def salva(fig, nome):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{nome}.{ext}", dpi=200)
    plt.close(fig)
    print(f"-> {OUT}/{nome}.(pdf|png)")


def le_csv(nome):
    return list(csv.DictReader(open(RES / nome)))


# ---------------------------------------------------------------- E3
def fig_e3():
    linhas = le_csv("e3_placa_mbf.csv")
    agg = {}
    for l in linhas:
        agg.setdefault(l["esquema"], {"bytes": float(l["bytes"]), "v": []})["v"].append(float(l["dir_fpir1"]))
    for a in agg.values():
        a["m"], a["s"] = st.mean(a["v"]), st.stdev(a["v"])
    fam = [  # (rótulo, esquemas, cor, marcador)
        ("TurboQuant-mse (1–4 bits)", [f"TQ-mse-{b}b" for b in (1, 2, 3, 4)], AZUL, "o"),
        ("PCA + int8 (16–128 dim.)", [f"PCA-{k}" for k in (16, 32, 64, 128)], LARANJA, "s"),
        ("CSR (k = 16, 32, 64; rec)", [f"CSR-k{k} rec" for k in (16, 32, 64)], AGUA, "^"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    estilo(ax)
    f32, i8 = agg["float32"], agg["int8"]
    ax.axhline(f32["m"], color=TEXTO2, linewidth=1, linestyle=TRACO)
    ax.text(2048, f32["m"] + 0.012, f"float32 (2048 B): {br(f32['m'], 3)}", ha="right", va="bottom",
            fontsize=6.5, color=TEXTO2)
    ax.errorbar(i8["bytes"], i8["m"], yerr=i8["s"], marker="D", color=TEXTO2, markersize=5, linestyle="none",
                capsize=2, elinewidth=0.8)
    ax.annotate("int8", (i8["bytes"], i8["m"]), xytext=(0, -14), textcoords="offset points", ha="center",
                fontsize=7, color=TEXTO2)
    for rot, esqs, cor, mk in fam:
        pts = sorted((agg[e] for e in esqs), key=lambda a: a["bytes"])
        ax.errorbar([p["bytes"] for p in pts], [p["m"] for p in pts], yerr=[p["s"] for p in pts], color=cor,
                    marker=mk, markersize=5, linewidth=1.6, capsize=2, elinewidth=0.8, label=rot,
                    markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ticks = [18, 34, 64, 128, 256, 514, 2048]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=7)
    ax.set_xlim(14, 2600)
    ax.set_ylim(0.1, 1.0)
    ax.set_xlabel("Bytes por cadastro (escala log)", color=TEXTO)
    ax.set_ylabel("DIR @ FPIR 1%", color=TEXTO)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    salva(fig, "fig_e3_dir_bytes")


def fig_e3_delta_t():
    agg = {}
    for l in le_csv("e3_placa_mbf.csv"):
        a = agg.setdefault(l["esquema"], {"bytes": float(l["bytes"]), "v": []})
        a["v"].append(float(l["t_fpir1"]) - float(l["t_ref"]))
    for a in agg.values():
        a["m"], a["s"] = st.mean(a["v"]), st.stdev(a["v"])
    fam = [  # (rótulo, esquemas, cor, marcador, traço, marcador vazado)
        ("TurboQuant-mse (1–4 bits)", [f"TQ-mse-{b}b" for b in (1, 2, 3, 4)], AZUL, "o", "-", False),
        ("PCA + int8 (16–128 dim.)", [f"PCA-{k}" for k in (16, 32, 64, 128)], LARANJA, "s", "-", False),
        ("CSR rec (k = 16, 32, 64)", [f"CSR-k{k} rec" for k in (16, 32, 64)], AGUA, "^", "-", False),
        ("CSR z (k = 16, 32, 64)", [f"CSR-k{k} z" for k in (16, 32, 64)], AGUA, "^", TRACO, True),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    estilo(ax)
    ax.axhspan(-0.01, 0.01, color=GRADE, alpha=0.7, linewidth=0)
    ax.axhline(0, color=TEXTO2, linewidth=1, linestyle=TRACO)
    ax.text(2400, 0.013, "limiar do float32", ha="right", va="bottom", fontsize=6.5, color=TEXTO2)
    for rot, esqs, cor, mk, ls, vazado in fam:
        pts = sorted((agg[e] for e in esqs), key=lambda a: a["bytes"])
        ax.errorbar([p["bytes"] for p in pts], [p["m"] for p in pts], yerr=[p["s"] for p in pts], color=cor,
                    marker=mk, markersize=5, linewidth=1.6, linestyle=ls, capsize=2, elinewidth=0.8, label=rot,
                    markerfacecolor="white" if vazado else cor, markeredgecolor=cor if vazado else "white",
                    markeredgewidth=1.0 if vazado else 0.8)
    sinal = lambda v, c: f"{v:+.{c}f}".replace(".", ",").replace("-", "\u2212")  # noqa: E731
    for esq, dx, ha in (("TQ-mse-1b", -7, "right"), ("PCA-16", 7, "left")):
        a = agg[esq]
        ax.annotate(sinal(a["m"], 3), (a["bytes"], a["m"]), xytext=(dx, -2), textcoords="offset points",
                    ha=ha, va="center", fontsize=6.5, color=TEXTO)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ticks = [18, 34, 64, 128, 256, 2048]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks], fontsize=7)
    ax.set_xlim(14, 2600)
    ax.set_ylim(-0.1, 0.5)
    ax.set_xlabel("Bytes por cadastro (escala log)", color=TEXTO)
    ax.set_ylabel("Δt do limiar @ FPIR 1%", color=TEXTO)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: sinal(v, 1) if abs(v) > 1e-9 else "0"))
    ax.legend(fontsize=6.3, frameon=False, loc="upper right")
    salva(fig, "fig_e3_delta_t")


# ---------------------------------------------------------------- E4
def fig_e4_fpir():
    linhas = le_csv("e4_escala.csv")
    series = [  # (esquema, rótulo direto, cor, marcador, traço)
        ("float32", "float32", TEXTO2, "D", "-"),
        ("TQ-mse-4b cos", "mse 4b", AZUL, "o", "-"),
        ("TQ-mse-2b cos", "mse 2b", AZUL, "s", "--"),
        ("TQ-mse-1b cos", "mse 1b", AZUL, "^", ":"),
        ("TQ-prod-2b ip", "prod 2b", LARANJA, "s", "--"),
        ("TQ-prod-1b ip", "prod 1b", LARANJA, "^", ":"),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    estilo(ax)
    ax.axhline(1.0, color=TEXTO, linewidth=1, linestyle=TRACO)
    ax.text(4300, 1.07, "meta 1%", ha="left", va="bottom", fontsize=7, color=TEXTO)
    fim = {}
    for esq, rot, cor, mk, ls in series:
        pts = sorted(((int(l["N"]), 100 * float(l["fpir_t"])) for l in linhas if l["esquema"] == esq))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=cor, marker=mk, linestyle=ls, linewidth=1.5,
                markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
        fim[esq] = (pts[-1][1], rot)
    # rótulos diretos na ponta direita; float32 e mse 4b quase coincidem, então afasta na vertical
    desloc = {"float32": 1.18, "TQ-mse-4b cos": 0.84}
    for esq, rot, *_ in series:
        y, _ = fim[esq]
        ax.text(26800, y * desloc.get(esq, 1.0), f"{rot}: {br(y)}%", va="center", ha="left", fontsize=6.3,
                color=TEXTO)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ns = [1665, 5000, 10000, 24287]
    ax.set_xticks(ns)
    ax.set_xticklabels(["1.665", "5 mil", "10 mil", "24.287"], fontsize=7)
    ax.set_xlim(1400, 24287 * 1.08)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_ylim(0.09, 40)
    ax.set_xlabel("Cadastros na galeria N (escala log)", color=TEXTO)
    ax.set_ylabel("Falso aceite no limiar fixo (%)", color=TEXTO)
    # cores: cinza = float32, azul = TurboQuant-mse (cosseno), laranja = TurboQuant-prod (prod. interno)
    from matplotlib.lines import Line2D
    leg = [Line2D([], [], color=TEXTO2, marker="D", markersize=4, label="float32"),
           Line2D([], [], color=AZUL, marker="o", markersize=4, label="TQ-mse (cosseno)"),
           Line2D([], [], color=LARANJA, marker="s", markersize=4, label="TQ-prod (prod. interno)")]
    ax.legend(handles=leg, fontsize=6.3, frameon=False, loc="lower left", bbox_to_anchor=(-0.16, 1.0), ncol=3,
              handlelength=1.6, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_e4_fpir_n.{ext}", dpi=200)
    plt.close(fig)
    print(f"-> {OUT}/fig_e4_fpir_n.(pdf|png)")


def fig_e4_filtro():
    linhas = {l["filtro"]: l for l in le_csv("e4_filtro.csv")}
    ordem = [  # (filtro, rótulo do eixo, cor) — pares de mesmo orçamento lado a lado
        ("KS2-pol L32 m256", "KS2-pol L32", AZUL),
        ("KS2-sym L32 m256", "KS2-sym L32", AZUL),
        ("SimHash 256b", "SimHash 256 b", LARANJA),
        ("KS2-pol L64 m256", "KS2-pol L64", AZUL),
        ("SimHash 512b", "SimHash 512 b", LARANJA),
    ]
    ex = linhas["exaustivo int8"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    estilo(ax, grade="x")
    ys = [0, 1, 2, 3.4, 4.4]  # folga entre o grupo de ~32 B e o de ~64 B
    for y, (f, rot, cor) in zip(ys, ordem):
        l = linhas[f]
        b = float(l["bytes_lidos_por_cadastro"])
        ax.barh(y, b, height=0.7, color=cor, edgecolor="white", linewidth=0.6)
        desc = 100 * float(l["descartados"])
        ax.text(b + 8, y, f"{br(b)} B · recall {br(100 * float(l['recall_pares']))}% · descarta {br(desc, 3)}%",
                va="center", ha="left", fontsize=6, color=TEXTO)
    bex = float(ex["bytes_lidos_por_cadastro"])
    ax.axvline(bex, color=TEXTO2, linewidth=1, linestyle=TRACO)
    ax.text(bex - 6, 5.15, f"exaustivo int8: {br(bex, 0)} B", ha="right", va="center", fontsize=6.5, color=TEXTO2)
    ax.set_yticks(ys)
    ax.set_yticklabels([o[1] for o in ordem], fontsize=7, color=TEXTO)
    ax.invert_yaxis()
    ax.set_ylim(5.5, -0.6)
    ax.set_xlim(0, 540)
    ax.xaxis.set_major_formatter(MILHAR)
    ax.set_xlabel("Bytes lidos por cadastro (N = 24.287)", color=TEXTO)
    salva(fig, "fig_e4_filtro")


# ---------------------------------------------------------------- E5
def barras(nomes, vals, cores, rotulos, ylabel, nome, ylim):
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    estilo(ax, grade="y")
    xs = range(len(nomes))
    ax.bar(xs, vals, width=0.62, color=cores, edgecolor="white", linewidth=0.6)
    for x, v, r in zip(xs, vals, rotulos):
        ax.text(x, v + ylim * 0.015, r, ha="center", va="bottom", fontsize=6.8, color=TEXTO, linespacing=1.1)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(nomes, fontsize=7.5, color=TEXTO)
    ax.set_ylim(0, ylim)
    ax.yaxis.set_major_formatter(MILHAR)
    ax.set_ylabel(ylabel, color=TEXTO)
    salva(fig, nome)


def fig_e5_pipeline():
    """Tempo por consulta na placa, galeria de 5.000: varredura exaustiva TQ-4b x busca com filtro KS2 (E5b)."""
    r = json.load(open(RES / "e5b_placa.json"))["resumo"]
    etapas = [("us_rotacao_mediana", "rotação", TEXTO2), ("us_tabela_mediana", "tabela KS2", AGUA),
              ("us_filtro_mediana", "filtro KS2", AZUL), ("us_exata_mediana", "exata", LARANJA)]
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    estilo(ax, grade="x")
    ex = r["us_exaustivo_mediana"] / 1000
    ax.barh(1, ex, height=0.5, color=TEXTO2, edgecolor="white", linewidth=0.6)
    ax.text(ex + 1.5, 1, f"{br(ex, 1)} ms", va="center", fontsize=7, color=TEXTO)
    x0 = 0
    for k, rot, cor in etapas:
        v = r[k] / 1000
        ax.barh(0, max(v, 0.3), left=x0, height=0.5, color=cor, edgecolor="white", linewidth=1.2,
                label=f"{rot} ({br(v, 1)} ms)")
        x0 += v
    tot = r["us_total_mediana"] / 1000
    ax.text(tot + 1.5, 0, f"{br(tot, 1)} ms", va="center", fontsize=7, color=TEXTO)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["filtro KS2\n+ exata", "exaustiva\nTQ 4 bits"], fontsize=7.5, color=TEXTO)
    ax.set_xlim(0, ex * 1.18)
    ax.xaxis.set_major_formatter(VIRGULA)
    ax.set_xlabel(f"ms por consulta (galeria de {br(r['n'], 0)})", color=TEXTO)
    ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.42))
    fig.subplots_adjust(bottom=0.42, left=0.2)
    salva(fig, "fig_e5_pipeline")


def fig_e5():
    d = json.load(open(RES / "e5_placa.json"))
    # capacidade corrigida (E5b): sobrecarga fixa de cada formato alocada de verdade, bancada liberada antes
    cap = json.load(open(RES / "e5b_placa.json"))["resumo"]["capacidade"]
    chaves = [("float32", "float32"), ("int8", "int8"), ("tq4", "TQ 4 bits"), ("tq4+ks2", "TQ 4 bits\n+ KS2")]
    vals = [cap[k] for k, _ in chaves]
    rot = [f"{br(v, 0)}\n({br(v / cap['float32'])}×)" for v in vals]
    cores = [TEXTO2, TEXTO2, AZUL, AZUL]
    barras([n for _, n in chaves], vals, cores, rot, "Cadastros na PSRAM livre", "fig_e5_capacidade", 13000)
    fig_e5_pipeline()

    v = next(r for r in d["varredura"] if r["n"] == 1000)  # único N em que os quatro formatos couberam
    n = v["n"]
    chaves = [("float32_us", "float32"), ("int8_us", "int8"), ("tq4_us", "TQ 4 bits"), ("ks2_us", "KS2")]
    vals = [v[k] / n for k, _ in chaves]
    rot = [f"{br(x, 2)} µs" for x in vals]
    cores = [TEXTO2, TEXTO2, AZUL, AGUA]
    fig_ylim = 31
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    estilo(ax, grade="y")
    xs = range(len(vals))
    ax.bar(xs, vals, width=0.62, color=cores, edgecolor="white", linewidth=0.6)
    for x, y, r in zip(xs, vals, rot):
        ax.text(x, y + 0.5, r, ha="center", va="bottom", fontsize=6.8, color=TEXTO)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([c for _, c in chaves], fontsize=7.5, color=TEXTO)
    ax.set_ylim(0, fig_ylim)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_ylabel("Varredura por cadastro (µs)", color=TEXTO)
    ax.set_xlabel(f"Formato (ESP32-S3, galeria de {br(n, 0)} cadastros)", color=TEXTO, fontsize=8)
    salva(fig, "fig_e5_tempo")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig_e3()
    fig_e3_delta_t()
    fig_e4_fpir()
    fig_e4_filtro()
    fig_e5()


if __name__ == "__main__":
    main()
