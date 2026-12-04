# Relatório de Diagnóstico e Auditoria de Dados de Campo e Drone

**Projeto:** Modelagem de Invasão de Capim-Gordura (*Melinis minutiflora*) via Imagens de Drone
**Localização:** Chapada dos Veadeiros - GO
**Data da Auditoria:** 04/12/2026 12:09

---

## 1. Resumo Executivo da Auditoria

- **Total de Parcelas Amostradas:** 50
- **Parcelas com Soma de Proporção Íntegra (≈ 100%):** 47 / 50
  - **Alerta:** 3 parcelas apresentaram soma de proporções diferente de 1.0.
- **Dimensões Físicas dos Polígonos:**
  - Área média: **25.12 m²** (Mín: 22.68 m², Máx: 28.39 m²)
  - Parcelas com desvio > 10% da área teórica de 25 m²: **2**

## 2. Metadados e Consistência dos Rasters de Voo

| Voo | Categoria | CRS | Resolução X (cm) | Resolução Y (cm) | Dtype | Bandas |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Voo 1 | Ortomosaico | `EPSG:4326` | **3.02 cm** | **3.02 cm** | `uint16` | 7 |
| Voo 2 | Ortomosaico | `EPSG:4326` | **2.88 cm** | **2.88 cm** | `uint16` | 7 |
| Voo 3 | Ortomosaico | `EPSG:4326` | **2.76 cm** | **2.76 cm** | `uint16` | 7 |
| Voo 4 | Ortomosaico | `EPSG:4326` | **2.88 cm** | **2.88 cm** | `uint16` | 7 |
| Voo 5 | Ortomosaico | `EPSG:4326` | **2.78 cm** | **2.78 cm** | `uint16` | 7 |
| Voo 6 | Ortomosaico | `EPSG:4326` | **2.82 cm** | **2.82 cm** | `uint16` | 7 |
| Voo 1 | DEM | `EPSG:4326` | **12.08 cm** | **12.08 cm** | `float32` | 1 |
| Voo 2 | DEM | `EPSG:4326` | **11.52 cm** | **11.52 cm** | `float32` | 1 |
| Voo 3 | DEM | `EPSG:4326` | **11.04 cm** | **11.04 cm** | `float32` | 1 |
| Voo 4 | DEM | `EPSG:4326` | **11.52 cm** | **11.52 cm** | `float32` | 1 |
| Voo 5 | DEM | `EPSG:4326` | **11.12 cm** | **11.12 cm** | `float32` | 1 |
| Voo 6 | DEM | `EPSG:4326` | **11.28 cm** | **11.28 cm** | `float32` | 1 |

## 3. Distribuição das Parcelas por Voo

| Voo Detectado | Quantidade de Parcelas |
| :--- | :--- |
| Voo 1 | 18 |
| Voo 3 | 17 |
| Voo 5 | 11 |
| Voo 2 | 4 |

## 4. Estatísticas Descritivas das Variáveis de Resposta

|          |   count |     mean |       std |   min |      25% |     50% |       75% |    max |
|:---------|--------:|---------:|----------:|------:|---------:|--------:|----------:|-------:|
| p_gord   |      50 |  0.36375 | 0.308259  |  0    |  0.10375 |  0.3275 |  0.5575   |  0.99  |
| p_nat    |      50 |  0.51715 | 0.277553  |  0    |  0.36    |  0.475  |  0.7425   |  0.98  |
| p_solo   |      50 |  0.10555 | 0.17348   |  0    |  0.00625 |  0.02   |  0.123125 |  0.66  |
| p_outros |      50 |  0.01625 | 0.0582269 |  0    |  0       |  0      |  0.01     |  0.405 |
| area_m2  |      50 | 25.1174  | 1.30997   | 22.68 | 24.225   | 25.02   | 25.9825   | 28.39  |

