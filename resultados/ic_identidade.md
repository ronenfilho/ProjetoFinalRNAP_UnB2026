# IC 95% por bootstrap de identidades (1000 reamostragens; 1665 identidades genuínas, 4034 impostoras) e diferença pareada contra o float32

Limiar recalibrado (FPIR 1%) recalculado em cada reamostragem. "Fora da calibração": limiar em metade das impostoras, medido na outra metade (200 divisões).

| Esquema | DIR@FPIR1% [IC 95%] | Diferença vs float32 [IC 95%] | DIR fora da calibração | FPIR fora da calibração [IC] |
|---|---|---|---|---|
| float32 | 0.892 [0.869; 0.913] | +0.000 [+0.000; +0.000] | 0.893 | 1.06% [0.50; 1.74] |
| TQ-mse-3b cos | 0.889 [0.866; 0.908] | -0.003 [-0.010; +0.003] | 0.889 | 1.06% [0.40; 1.64] |
| TQ-mse-4b cos | 0.894 [0.871; 0.913] | +0.002 [-0.004; +0.006] | 0.893 | 1.06% [0.54; 1.74] |
| TQ-prod-1b ip | 0.762 [0.721; 0.801] | -0.130 [-0.158; -0.106] | 0.762 | 1.05% [0.59; 1.74] |
