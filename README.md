# ProjetoFinalRNAP_UnB2026

Projeto final de **Redes Neurais e Aprendizado Profundo** (PPGI0034/PPMEC0070, UnB, 2026/2) — Ronen R. S. Filho.

**Galerias biométricas comprimidas na borda:** quantização e esparsificação de embeddings faciais para
identificação em conjunto aberto em microcontroladores (ESP32-S3).

Pergunta: até que ponto embeddings faciais podem ser comprimidos (TurboQuant, CSRv2) mantendo a taxa de
identificação (DIR) com no máximo 1% de falso aceite (FPIR) no LFW, e quanto isso amplia a galeria num ESP32-S3?

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `rnap/protocolo.py` | Protocolo de identificação em conjunto aberto no LFW (galeria, sondas genuínas e impostoras, DIR/FPIR) |
| `rnap/turboquant.py` | TurboQuant-mse/prod (implementação própria a partir do artigo) e linhas de base (int8, SQ uniforme, sinal) |
| `scripts/extrair_embeddings_placa.py` | Coleta dos embeddings no ESP32-S3 pela USB nativa |
| `scripts/extrair_embeddings_insightface.py` | Embeddings de referência no computador (MobileFaceNet do InsightFace) |
| `scripts/e2_turboquant.py` | Experimentos E1/E2 (linha de base e compressão da galeria) |
| `resultados/` | Tabelas e logs dos experimentos |

## Reprodução

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy onnxruntime opencv-python-headless scikit-image matplotlib torch insightface pyserial pillow
# LFW em dados/lfw (ex.: espelho do figshare usado pelo scikit-learn)
.venv/bin/python scripts/extrair_embeddings_insightface.py
.venv/bin/python scripts/e2_turboquant.py --emb insightface_mbf
```

Os embeddings ficam em `dados/` e **não são versionados** (dados biométricos derivados).

## Referências (ICLR 2026)

- ZANDIEH, A. et al. TurboQuant: online vector quantization with near-optimal distortion rate. ICLR, 2026.
- GUO, L. et al. CSRv2: unlocking ultra-sparse embeddings. ICLR, 2026.
- LU, K.; XIAO, C.; ISHIKAWA, Y. Probabilistic kernel function for fast angle testing. ICLR, 2026.
