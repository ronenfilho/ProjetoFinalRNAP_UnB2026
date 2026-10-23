# E4b — pré-filtro na galeria de 24287 cadastros (metade B das consultas)

| filtro | bytes_codigo | descartados | recall_pares | dir_t | fpir_t | bytes_lidos_por_cadastro | operacoes_por_cadastro |
|---|---|---|---|---|---|---|---|
| KS2-pol L32 m256 | 34 | 0.9997 | 0.9934 | 0.8857 | 0.0398 | 34.1545 | 32 consultas + 1 div |
| KS2-sym L32 m256 | 34 | 0.9997 | 0.9881 | 0.8817 | 0.0377 | 34.1399 | 32 consultas + 1 div |
| KS2-pol L64 m256 | 66 | 1.0000 | 0.9894 | 0.8824 | 0.0384 | 66.0218 | 64 consultas + 1 div |
| SimHash 256b | 32 | 0.9857 | 0.9848 | 0.8837 | 0.0384 | 39.3286 | 8 XOR+popcount (32 b) |
| SimHash 512b | 64 | 0.9983 | 0.9835 | 0.8850 | 0.0391 | 64.8548 | 16 XOR+popcount (32 b) |
| exaustivo int8 | 514 | 0.0000 | 1.0000 | 0.8877 | 0.0398 | 514.0000 | 512 MAC |
