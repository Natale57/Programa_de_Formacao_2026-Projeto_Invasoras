# Relatório de Correlações com a Invasão (`p_gord`)

**Projeto:** Predição de Invasão de Capim-Gordura (*Melinis minutiflora*) via UAV
**Amostras Utilizadas:** 47 parcelas válidas íntegras
**Data da Geração:** 04/12/2026 12:19

---

## Tabela de Correlações de Todos os 64 Preditores (Ordenada por Módulo |r|)

|   Rank | Feature               |   Pearson_r |   Abs_r | Direcao      |
|-------:|:----------------------|------------:|--------:|:-------------|
|      1 | rgri_rcvq             |      0.6486 |  0.6486 | Positiva (+) |
|      2 | ngrdi_iqr             |      0.6395 |  0.6395 | Positiva (+) |
|      3 | ngrdi_std             |      0.6276 |  0.6276 | Positiva (+) |
|      4 | rgri_iqr              |      0.6236 |  0.6236 | Positiva (+) |
|      5 | rgri_cv               |      0.6221 |  0.6221 | Positiva (+) |
|      6 | rgri_std              |      0.6051 |  0.6051 | Positiva (+) |
|      7 | ari2_p90              |      0.5535 |  0.5535 | Positiva (+) |
|      8 | frac_ndvi_ge_055      |      0.5511 |  0.5511 | Positiva (+) |
|      9 | dem_roughness_std     |      0.5379 |  0.5379 | Positiva (+) |
|     10 | dem_amplitude_p95_p05 |      0.5284 |  0.5284 | Positiva (+) |
|     11 | ari2_mean             |      0.5275 |  0.5275 | Positiva (+) |
|     12 | exg_p10               |     -0.5232 |  0.5232 | Negativa (-) |
|     13 | gndvi_p90             |      0.5207 |  0.5207 | Positiva (+) |
|     14 | exg_std               |      0.5083 |  0.5083 | Positiva (+) |
|     15 | ari2_median           |      0.4958 |  0.4958 | Positiva (+) |
|     16 | ndvi_p90              |      0.4946 |  0.4946 | Positiva (+) |
|     17 | ari2_p10              |      0.4895 |  0.4895 | Positiva (+) |
|     18 | gndvi_mean            |      0.4688 |  0.4688 | Positiva (+) |
|     19 | gndvi_median          |      0.4429 |  0.4429 | Positiva (+) |
|     20 | gndvi_p10             |      0.4361 |  0.4361 | Positiva (+) |
|     21 | ngrdi_p10             |     -0.4247 |  0.4247 | Negativa (-) |
|     22 | ndre_std              |      0.4103 |  0.4103 | Positiva (+) |
|     23 | frac_ndvi_025_055     |     -0.3966 |  0.3966 | Negativa (-) |
|     24 | exg_iqr               |      0.3909 |  0.3909 | Positiva (+) |
|     25 | rgri_skew             |     -0.389  |  0.389  | Negativa (-) |
|     26 | ndvi_mean             |      0.3868 |  0.3868 | Positiva (+) |
|     27 | ndre_skew             |      0.3553 |  0.3553 | Positiva (+) |
|     28 | ari2_std              |      0.3519 |  0.3519 | Positiva (+) |
|     29 | ndre_iqr              |      0.3467 |  0.3467 | Positiva (+) |
|     30 | ndvi_skew             |      0.3341 |  0.3341 | Positiva (+) |
|     31 | ndvi_p10              |      0.3255 |  0.3255 | Positiva (+) |
|     32 | ndvi_std              |      0.3157 |  0.3157 | Positiva (+) |
|     33 | ndvi_median           |      0.3109 |  0.3109 | Positiva (+) |
|     34 | ngrdi_median          |     -0.3096 |  0.3096 | Negativa (-) |
|     35 | exg_median            |     -0.3007 |  0.3007 | Negativa (-) |
|     36 | ngrdi_mean            |     -0.258  |  0.258  | Negativa (-) |
|     37 | frac_ndvi_lt_025      |     -0.2579 |  0.2579 | Negativa (-) |
|     38 | ngrdi_skew            |      0.2473 |  0.2473 | Positiva (+) |
|     39 | gndvi_rcvq            |     -0.2355 |  0.2355 | Negativa (-) |
|     40 | exg_mean              |     -0.22   |  0.22   | Negativa (-) |
|     41 | ari2_iqr              |      0.2129 |  0.2129 | Positiva (+) |
|     42 | ndvi_iqr              |      0.2117 |  0.2117 | Positiva (+) |
|     43 | rgri_p90              |      0.2067 |  0.2067 | Positiva (+) |
|     44 | rgri_p10              |     -0.1779 |  0.1779 | Negativa (-) |
|     45 | gndvi_skew            |      0.1714 |  0.1714 | Positiva (+) |
|     46 | gndvi_cv              |     -0.1651 |  0.1651 | Negativa (-) |
|     47 | ndre_cv               |      0.1606 |  0.1606 | Positiva (+) |
|     48 | ari2_skew             |      0.1501 |  0.1501 | Positiva (+) |
|     49 | gndvi_iqr             |     -0.1418 |  0.1418 | Negativa (-) |
|     50 | ari2_rcvq             |     -0.1416 |  0.1416 | Negativa (-) |
|     51 | ndvi_cv               |      0.131  |  0.131  | Positiva (+) |
|     52 | ngrdi_p90             |      0.1284 |  0.1284 | Positiva (+) |
|     53 | ndre_rcvq             |      0.1235 |  0.1235 | Positiva (+) |
|     54 | rgri_median           |      0.1099 |  0.1099 | Positiva (+) |
|     55 | exg_p90               |      0.087  |  0.087  | Positiva (+) |
|     56 | ndre_p90              |      0.0686 |  0.0686 | Positiva (+) |
|     57 | rgri_mean             |      0.0637 |  0.0637 | Positiva (+) |
|     58 | exg_skew              |      0.0633 |  0.0633 | Positiva (+) |
|     59 | ndre_p10              |     -0.0519 |  0.0519 | Negativa (-) |
|     60 | ari2_cv               |      0.0418 |  0.0418 | Positiva (+) |
|     61 | gndvi_std             |     -0.0396 |  0.0396 | Negativa (-) |
|     62 | ndre_median           |     -0.0381 |  0.0381 | Negativa (-) |
|     63 | ndvi_rcvq             |      0.0339 |  0.0339 | Positiva (+) |
|     64 | ndre_mean             |     -0.0123 |  0.0123 | Negativa (-) |
