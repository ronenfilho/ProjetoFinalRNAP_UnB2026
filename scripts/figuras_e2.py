#!/usr/bin/env python3
"""Figuras do E2 (embeddings da placa) para o artigo e os slides.

[código próprio]

  fig_e2_dir_bytes:  DIR@FPIR1% (limiar recalibrado) x bytes por cadastro, escala log, por família de compressão.
  fig_e2_fpir_bits:  FPIR no limiar fixo do float32 (sem recalibrar) x bits por dimensão; linha da meta de 1%.

Paleta categórica validada (scripts/validate_palette.js da skill dataviz): azul, laranja, verde-água, em ordem fixa;
marcadores diferentes e rótulos diretos como codificação secundária (o verde-água fica abaixo de 3:1 no fundo).

Uso: .venv/bin/python scripts/figuras_e2.py [--emb placa_mbf]
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

VIRGULA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))  # decimal com vírgula (texto em português)

RAIZ = Path(__file__).resolve().parent.parent
AZUL, LARANJA, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXTO, TEXTO2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

FAMILIAS = [  # (rótulo, prefixo do esquema, pontuação, cor, marcador)
    ("TurboQuant-mse (cosseno)", "TQ-mse", "cos", AZUL, "o"),
    ("TurboQuant-prod (prod. interno)", "TQ-prod", "ip", LARANJA, "s"),
    ("Quantização escalar ingênua", "SQ", "cos", AGUA, "^"),
]


def estilo(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXTO2)
    ax.tick_params(colors=TEXTO2, labelsize=8)
    ax.grid(True, color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="placa_mbf")
    args = ap.parse_args()
    linhas = list(csv.DictReader(open(RAIZ / "resultados" / f"e2_{args.emb}.csv")))
    for l in linhas:
        for c in ("bytes", "rank1", "t_fpir1", "dir_fpir1", "dir_t", "fpir_t"):
            l[c] = float(l[c])
    pega = lambda esq, pont: next(l for l in linhas if l["esquema"] == esq and l["pontuacao"] == pont)  # noqa: E731
    out = RAIZ / "resultados" / "figuras"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    # --- DIR x bytes ---
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    estilo(ax)
    f32 = pega("float32", "cos")
    ax.axhline(f32["dir_fpir1"], color=TEXTO2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(2048, f32["dir_fpir1"] + 0.004, "float32 (2048 B)", ha="right", va="bottom", fontsize=7, color=TEXTO2)
    i8 = pega("int8", "cos")
    ax.plot(i8["bytes"], i8["dir_fpir1"], marker="D", color=TEXTO2, markersize=5, linestyle="none")
    ax.annotate("int8", (i8["bytes"], i8["dir_fpir1"]), xytext=(0, -11), textcoords="offset points",
                ha="center", fontsize=7, color=TEXTO2)
    for rot, pref, pont, cor, mk in FAMILIAS:
        pts = sorted((pega(f"{pref}-{b}b", pont) for b in (1, 2, 3, 4)), key=lambda l: l["bytes"])
        ax.plot([p["bytes"] for p in pts], [p["dir_fpir1"] for p in pts], color=cor, marker=mk,
                markersize=5, linewidth=1.6, label=rot, markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([64, 128, 256, 512, 2048])
    ax.set_xticklabels(["64", "128", "256", "512", "2048"])
    ax.set_xlabel("Bytes por cadastro (escala log)", color=TEXTO)
    ax.set_ylabel("DIR @ FPIR 1%", color=TEXTO)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_e2_dir_bytes.{ext}", dpi=200)
    plt.close(fig)

    # --- FPIR no limiar fixo x bits ---
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    estilo(ax)
    bits = [1, 2, 3, 4]
    larg = 0.26
    for j, (rot, pref, pont, cor, _) in enumerate(FAMILIAS):
        ys = [100 * pega(f"{pref}-{b}b", pont)["fpir_t"] for b in bits]
        xs = [b + (j - 1) * larg for b in bits]
        ax.bar(xs, ys, width=larg - 0.03, color=cor, label=rot, edgecolor="white", linewidth=0.6)
        for x, y in zip(xs, ys):
            if y >= 2:
                ax.text(x, y + 0.15, f"{y:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=6.5, color=TEXTO)
    ax.axhline(1.0, color=TEXTO, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.55, 1.2, "meta 1%", ha="left", fontsize=7, color=TEXTO)
    ax.yaxis.set_major_formatter(VIRGULA)
    ax.set_xticks(bits)
    ax.set_xticklabels([f"{b} bit" + ("s" if b > 1 else "") for b in bits])
    ax.set_ylabel("Falso aceite no limiar fixo (%)", color=TEXTO)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_e2_fpir_bits.{ext}", dpi=200)
    plt.close(fig)
    print(f"-> {out}/fig_e2_dir_bytes.(pdf|png), fig_e2_fpir_bits.(pdf|png)")


if __name__ == "__main__":
    main()
