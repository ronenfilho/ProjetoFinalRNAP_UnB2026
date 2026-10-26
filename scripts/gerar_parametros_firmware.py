#!/usr/bin/env python3
"""Gera o cabeçalho C com os parâmetros do TurboQuant usados pela galeria do porteiro (firmware ESP32-S3):
sinais da rotação de Hadamard randomizada (3 x 512, semente 0) e centróides de Lloyd-Max (2 e 4 bits, d = 512).
Garante que a placa e o computador usem exatamente o mesmo quantizador. [código próprio]

Uso: .venv/bin/python scripts/gerar_parametros_firmware.py <saida.h>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import turboquant as T  # noqa: E402

D, SEED = 512, 0
s = T.sinais_hadamard(D, SEED)                      # +1/-1, [3, D]
bits = (s < 0).astype(np.uint8)                     # 1 = negativo
pacote = np.packbits(bits, axis=1, bitorder="little")  # [3, D/8]
c4 = T.lloyd_max_esfera(D, 4)
c2 = T.lloyd_max_esfera(D, 2)
linhas = ["// Gerado por ProjetoFinalRNAP_UnB2026/scripts/gerar_parametros_firmware.py — não editar à mão.",
          "// TurboQuant-mse da galeria: rotação de Hadamard randomizada H·D3·H·D2·H·D1 (D_i = sinais abaixo,",
          f"// bit 1 = -1, ordem little-endian por byte; semente {SEED}) e centróides de Lloyd-Max para d = {D}.",
          "#pragma once", "#include <cstdint>", "",
          f"constexpr int TQ_D = {D};",
          f"static const uint8_t TQ_SINAIS[3][{D // 8}] = {{"]
for r in pacote:
    linhas.append("    {" + ", ".join(f"0x{b:02x}" for b in r) + "},")
linhas.append("};")
linhas.append("static const float TQ_CENTROIDES_4B[16] = {" + ", ".join(f"{v:.9e}f" for v in c4) + "};")
linhas.append("static const float TQ_CENTROIDES_2B[4] = {" + ", ".join(f"{v:.9e}f" for v in c2) + "};")
Path(sys.argv[1]).write_text("\n".join(linhas) + "\n")
print("ok:", sys.argv[1])
