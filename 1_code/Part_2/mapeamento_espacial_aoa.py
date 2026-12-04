import sys
import re
import time
import struct
import argparse
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
import pyproj
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import from_bounds
except ImportError:
    print("ERRO: 'rasterio' não encontrado. Ative o ambiente: conda activate eco-env")
    sys.exit(1)

warnings.filterwarnings("ignore")

# Estilo visual 
sns.set_theme(style="white")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "figure.titlesize": 14,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

# =============================================================================
# 1. PAINEL DE CONFIGURAÇÃO DO MODELO E DAS MÁSCARAS
# =============================================================================

# A) Preditores do Modelo escolhido
PREDITORES_MODELO = sorted([
    "rgri_rcvq",
    "exg_p10",
    "ari2_p90",
    "dem_roughness_std",
    "rgri_skew"
])

# B) Hiperparâmetros do Random Forest
HIPERPARAMETROS_RF = {
    "n_estimators": 300,
    "max_depth": 5,
    "min_samples_leaf": 3,
    "max_features": "sqrt",
    "criterion": "absolute_error",
    "max_samples": None,
    "random_state": 20261110,
    "n_jobs": 1
}

# C) Limiares Biofísicos da Máscara Estrutural de Domínio Campestre (TODO: Revisar e calibrar)
LIMIAR_FLORESTA_ROUGHNESS_M = 0.35   # > 0.35 m de desvio vertical = dossel arbóreo/florestal
LIMIAR_FLORESTA_FRAC_NDVI55 = 0.25   # > 25% da célula com NDVI >= 0.55 = mata fechada
LIMIAR_ESTRADA_NDVI_MEDIAN  = 0.28   # < 0.28 de NDVI mediano = estrada / solo exposto
LIMIAR_ESTRADA_FRAC_NDVI25  = 0.35   # > 35% da célula com NDVI < 0.25 = leito estradal
LIMIAR_ESTRADA_EXG_P10      = -0.045 # < -0.045 de EXG P10 = cascalho / latossolo puro

# D) Configurações Espaciais
TAMANHO_CELULA_M = 5.0          # Grade de predição de 5x5 metros
N_BLOCOS_ESPACIAIS = 5          # 5 blocos para o SpatialBlock
TOLERANCIA_SOMA = 0.015         # Filtro de integridade das parcelas
CRS_METRICO = "EPSG:31983"

BASE_DIR = Path(".")
DATASET_PATH = BASE_DIR / "extracao_features_output" / "dataset_modelagem_curado.csv"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
ORTHO_DIR = BASE_DIR / "prc" / "orthomosaic"
DEM_DIR = BASE_DIR / "prc" / "dem"
OUTPUT_DIR = BASE_DIR / "mapeamento_mascarado_output"

MAPEAMENTO_VOOS = {
    1: {"nome": "Voo 1", "range": range(1, 10),  "ortho": "mirafloresp1-9.tif",   "dem": "mirafloresp1-9_dem.tif"},
    2: {"nome": "Voo 2", "range": range(10, 20), "ortho": "mirafloresp10-19.tif", "dem": "mirafloresp10-19_dem.tif"},
    3: {"nome": "Voo 3", "range": range(20, 35), "ortho": "mirafloresp20-34.tif", "dem": "mirafloresp20-34_dem.tif"},
    4: {"nome": "Voo 4", "range": range(35, 37), "ortho": "mirafloresp35-36.tif", "dem": "mirafloresp35-36_dem.tif"},
    5: {"nome": "Voo 5", "range": range(37, 43), "ortho": "mirafloresp37-42.tif", "dem": "mirafloresp37-42_dem.tif"},
    6: {"nome": "Voo 6", "range": range(43, 51), "ortho": "mirafloresp43-50.tif", "dem": "mirafloresp43-50_dem.tif"},
}


# =============================================================================
# 2. FUNÇÕES AUXILIARES DE AMBIENTE, ESTILO E COORDENADAS
# =============================================================================
def setup_environment():
    """Cria a estrutura de pastas separando VooFold e SpatialBlock."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for esq in ["VooFold", "SpatialBlock"]:
        (OUTPUT_DIR / esq / "figuras_3painel_mascaras").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / esq / "figuras_4painel_predicoes").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / esq / "rasters_preditos").mkdir(parents=True, exist_ok=True)
        
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
        
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_mapeamento_aoa.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente de mapeamento inicializado em: %s", OUTPUT_DIR.resolve())
    
        
def estilizar_mapa_limpo(ax):
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)


def extrair_coordenadas_reais_shp_puro(shp_path):
    shp_p = Path(shp_path)
    dbf_p = shp_p.with_suffix(".dbf")
    if not shp_p.exists() or not dbf_p.exists():
        return None
        
    ids_parcela = []
    with open(dbf_p, "rb") as fd:
        dbf_hdr = fd.read(32)
        num_records = struct.unpack("<I", dbf_hdr[4:8])[0]
        header_len = struct.unpack("<H", dbf_hdr[8:10])[0]
        record_len = struct.unpack("<H", dbf_hdr[10:12])[0]
        fields = []
        while fd.tell() < header_len - 1:
            f_desc = fd.read(32)
            if not f_desc or f_desc[0] == 0x0D:
                break
            f_name = f_desc[:11].split(b'\x00')[0].decode("latin1", errors="ignore").strip().lower()
            fields.append((f_name, chr(f_desc[11]), f_desc[16]))
        fd.seek(header_len)
        for idx_r in range(num_records):
            rec_bytes = fd.read(record_len)
            if not rec_bytes or rec_bytes[0] == 0x2A:
                continue
            offset = 1
            rec_dict = {}
            for f_name, _, f_len in fields:
                rec_dict[f_name] = rec_bytes[offset : offset + f_len].decode("latin1", errors="ignore").strip()
                offset += f_len
            m = re.search(r"(\d+)", str(rec_dict.get("id_parcela", idx_r + 1)))
            ids_parcela.append(int(m.group(1)) if m else (idx_r + 1))

    centroides = []
    with open(shp_p, "rb") as fs:
        header = fs.read(100)
        file_len_bytes = struct.unpack(">i", header[24:28])[0] * 2
        while fs.tell() < file_len_bytes:
            rec_hdr = fs.read(8)
            if len(rec_hdr) < 8:
                break
            _, content_len_words = struct.unpack(">ii", rec_hdr)
            content = fs.read(content_len_words * 2)
            stype = struct.unpack("<i", content[0:4])[0]
            if stype in (5, 15, 25):
                nparts, npts = struct.unpack("<ii", content[36:44])
                pts_off = 44 + 4 * nparts
                pts = [struct.unpack("<dd", content[pts_off + i*16 : pts_off + (i+1)*16]) for i in range(npts)]
                pts_u = pts[:-1] if (len(pts) > 3 and pts[0] == pts[-1]) else pts
                centroides.append((sum(p[0] for p in pts_u)/len(pts_u), sum(p[1] for p in pts_u)/len(pts_u)))
            else:
                centroides.append((np.nan, np.nan))

    transformer = pyproj.Transformer.from_crs("EPSG:4326", CRS_METRICO, always_xy=True)
    regs = []
    for id_p, (lon, lat) in zip(ids_parcela, centroides):
        if abs(lon) <= 180 and abs(lat) <= 90:
            x_u, y_u = transformer.transform(lon, lat)
        else:
            x_u, y_u = lon, lat
            lon, lat = transformer.transform(x_u, y_u, direction="INVERSE")
        regs.append({
            "id_parcela": int(id_p),
            "lon_wgs84": round(float(lon), 7),
            "lat_wgs84": round(float(lat), 7),
            "x_utm": round(float(x_u), 3),
            "y_utm": round(float(y_u), 3)
        })
    return pd.DataFrame(regs).sort_values("id_parcela").reset_index(drop=True)


# =============================================================================
# 3. MODELO E CALIBRAÇÃO DA AOA PARA VOOFOLD E SPATIALBLOCK
# =============================================================================
class ModeloMapeamentoAOA:
    """
    Treina o Random Forest e calcula os limiares da Área de Aplicabilidade (Meyer & Pebesma) separadamente para 'VooFold' e 'SpatialBlock'.
    """
    def __init__(self, features_names, rf_params):
        self.features_names = features_names
        self.rf = RandomForestRegressor(**rf_params)
        
    def fit(self, df_train):
        X = df_train[self.features_names].values
        y = df_train["p_gord"].values
        
        self.rf.fit(X, y)
        
        # Pesos por permutação para ponderar o espaço multidimensional da AOA
        perm = permutation_importance(self.rf, X, y, n_repeats=40, random_state=42, n_jobs=1)
        w_raw = np.maximum(perm.importances_mean, 0.01)
        self.weights_ = w_raw / np.sum(w_raw)
        
        self.mean_tr_ = np.mean(X, axis=0)
        self.std_tr_ = np.std(X, axis=0) + 1e-8
        self.X_tr_weighted_ = ((X - self.mean_tr_) / self.std_tr_) * self.weights_
        
        dist_mat = cdist(self.X_tr_weighted_, self.X_tr_weighted_, metric="euclidean")
        np.fill_diagonal(dist_mat, np.nan)
        self.d_bar_ = float(np.nanmean(dist_mat))
        
        # Calcula o limiar crítico de Tukey (Q75 + 1.5*IQR) para VooFold e para SpatialBlock
        self.limiares_aoa_ = {}
        for nome_esq, col_g in [("VooFold", "voo"), ("SpatialBlock", "bloco_espacial")]:
            grupos = df_train[col_g].values
            di_cv = []
            for i in range(len(df_train)):
                mask_other = (grupos != grupos[i])
                d_min = np.min(cdist(self.X_tr_weighted_[i:i+1], self.X_tr_weighted_[mask_other]))
                di_cv.append(d_min / self.d_bar_)
            q25, q75 = np.percentile(di_cv, [25, 75])
            self.limiares_aoa_[nome_esq] = float(q75 + 1.5 * (q75 - q25))
            logging.info("Limiar AOA calibrado [%s]: DI_max = %.4f (d_bar = %.4f)",
                         nome_esq, self.limiares_aoa_[nome_esq], self.d_bar_)
        return self

    def predecir_celulas(self, X_new):
        """Retorna predição central, incerteza inter-árvores e Índice de Dissimilaridade (DI)."""
        preds_trees = np.array([tree.predict(X_new) for tree in self.rf.estimators_], dtype=np.float32)
        pred_rf = np.clip(self.rf.predict(X_new), 0.0, 1.0).astype(np.float32)
        std_trees = np.std(preds_trees, axis=0).astype(np.float32)
        
        X_w = ((X_new - self.mean_tr_) / self.std_tr_) * self.weights_
        dists_to_train = cdist(X_w, self.X_tr_weighted_, metric="euclidean")
        d_min = np.min(dists_to_train, axis=1)
        di = (d_min / self.d_bar_).astype(np.float32)
        return pred_rf, std_trees, di


# =============================================================================
# 4. EXTRAÇÃO DE PREDITORES EM CÉLULAS DE 5x5m
# =============================================================================
def calcular_dicionario_features_celula(b1_v, b2_v, b3_v, g_v, r_v, re_v, nir_v, cell_d, med_rough_default):
    """
    Calcula o dicionário completo de estatísticas da célula 5x5m para suportar
    qualquer preditor que o usuário escolher configurar em PREDITORES_MODELO.
    """
    ndvi = (nir_v - r_v) / (nir_v + r_v + 1e-8)
    ndre = (nir_v - re_v) / (nir_v + re_v + 1e-8)
    gndvi = (nir_v - g_v) / (nir_v + g_ref_safe(g_v))
    rgri = r_v / g_ref_safe(g_v)
    ari2 = (nir_v / g_ref_safe(g_v)) - (nir_v / g_ref_safe(re_v))
    
    rgb_sum = b1_v + b2_v + b3_v + 1e-8
    exg = (2.0 * b2_v - b1_v - b3_v) / rgb_sum
    ngrdi = (b2_v - b1_v) / (b2_v + b1_v + 1e-8)
    
    d = {}
    for nome_ind, arr_i, eh_pos in [
        ("ndvi", ndvi, True), ("ndre", ndre, True), ("gndvi", gndvi, True),
        ("rgri", rgri, True), ("ari2", ari2, True), ("exg", exg, False), ("ngrdi", ngrdi, False)
    ]:
        p10, p25, p50, p75, p90 = np.percentile(arr_i, [10, 25, 50, 75, 90])
        m_val = float(np.mean(arr_i))
        s_val = float(np.std(arr_i))
        iqr_val = float(p75 - p25)
        d[f"{nome_ind}_mean"] = m_val
        d[f"{nome_ind}_std"] = s_val
        d[f"{nome_ind}_median"] = float(p50)
        d[f"{nome_ind}_iqr"] = iqr_val
        d[f"{nome_ind}_p10"] = float(p10)
        d[f"{nome_ind}_p90"] = float(p90)
        d[f"{nome_ind}_skew"] = float(skew(arr_i))
        if eh_pos:
            d[f"{nome_ind}_cv"] = s_val / (abs(m_val) + 1e-8)
            d[f"{nome_ind}_rcvq"] = iqr_val / (abs(float(p50)) + 1e-8)
            
    d["frac_ndvi_lt_025"] = float(np.mean(ndvi < 0.25))
    d["frac_ndvi_025_055"] = float(np.mean((ndvi >= 0.25) & (ndvi < 0.55)))
    d["frac_ndvi_ge_055"] = float(np.mean(ndvi >= 0.55))
    
    valid_d = (cell_d > -500) & (cell_d < 5000) & (~np.isnan(cell_d))
    if np.sum(valid_d) >= 12:
        rows_d, cols_d = np.where(valid_d)
        X_d = (cols_d - np.mean(cols_d)) * 0.12
        Y_d = (rows_d - np.mean(rows_d)) * 0.12
        Z_d = cell_d[rows_d, cols_d] - np.mean(cell_d[rows_d, cols_d])
        A_d = np.column_stack([X_d, Y_d, np.ones_like(X_d)])
        coeffs_d, _, _, _ = np.linalg.lstsq(A_d, Z_d, rcond=None)
        res_d = Z_d - (A_d @ coeffs_d)
        d["dem_roughness_std"] = float(np.std(res_d))
        p05_d, p95_d = np.percentile(res_d, [5, 95])
        d["dem_amplitude_p95_p05"] = float(p95_d - p05_d)
    else:
        d["dem_roughness_std"] = med_rough_default
        d["dem_amplitude_p95_p05"] = med_rough_default * 3.0
        
    return d


def g_ref_safe(arr):
    return arr + 1e-8


# =============================================================================
# 5. PROCESSAMENTO DE VOO E RENDERIZAÇÃO DOS PAINÉIS
# =============================================================================
def processar_e_renderizar_voo(voo_num, config_voo, df_valid, modelo_aoa):
    """
    Extrai a grade de 5x5m do voo uma única vez e gera os painéis
    separadamente para subdiretórios 'VooFold' e 'SpatialBlock'.
    """
    ortho_path = ORTHO_DIR / config_voo["ortho"]
    dem_path = DEM_DIR / config_voo["dem"]
    nome_voo = config_voo["nome"]
    
    if not ortho_path.exists() or not dem_path.exists():
        logging.warning("Rasters do %s não encontrados. Pulando...", nome_voo)
        return []
        
    t0 = time.time()
    logging.info(">>> Lendo e processando malha 5x5m do %s (%s)...", nome_voo, ortho_path.name)
    med_rough_def = float(df_valid["dem_roughness_std"].median())
    
    with rasterio.open(ortho_path) as src_o, rasterio.open(dem_path) as src_d:
        b_left, b_bottom, b_right, b_top = src_o.bounds
        crs_raster = src_o.crs
        
        geod = pyproj.Geod(ellps="WGS84")
        _, _, larg_m = geod.inv(b_left, b_bottom, b_right, b_bottom)
        _, _, alt_m = geod.inv(b_left, b_bottom, b_left, b_top)
        
        n_cols = max(1, int(np.floor(larg_m / TAMANHO_CELULA_M)))
        n_rows = max(1, int(np.floor(alt_m / TAMANHO_CELULA_M)))
        
        px_h_o = src_o.height / n_rows
        px_h_d = src_d.height / n_rows
        
        grid_rgb = np.ones((n_rows, n_cols, 3), dtype=np.float32)
        grid_dominio = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        grid_pred_bruta = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        grid_std = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        grid_di = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        
        chunk_rows = 10
        for r_start in range(0, n_rows, chunk_rows):
            r_end = min(n_rows, r_start + chunk_rows)
            
            y0_o, y1_o = int(round(r_start * px_h_o)), int(round(r_end * px_h_o))
            win_o = Window(0, y0_o, src_o.width, max(1, y1_o - y0_o))
            out_h_o = max(r_end - r_start, (y1_o - y0_o) // 2)
            out_w_o = max(n_cols, src_o.width // 2)
            arr_o = src_o.read(window=win_o, out_shape=(src_o.count, out_h_o, out_w_o)).astype(np.float32)
            
            y0_d, y1_d = int(round(r_start * px_h_d)), int(round(r_end * px_h_d))
            win_d = Window(0, y0_d, src_d.width, max(1, y1_d - y0_d))
            arr_d = src_d.read(1, window=win_d).astype(np.float32)
            
            feats_chunk = []
            meta_chunk = []
            
            sub_h_o = out_h_o / (r_end - r_start)
            sub_w_o = out_w_o / n_cols
            sub_h_d = arr_d.shape[0] / (r_end - r_start)
            sub_w_d = arr_d.shape[1] / n_cols
            
            for r_idx in range(r_start, r_end):
                r_loc = r_idx - r_start
                oy0, oy1 = int(round(r_loc * sub_h_o)), int(round((r_loc + 1) * sub_h_o))
                dy0, dy1 = int(round(r_loc * sub_h_d)), int(round((r_loc + 1) * sub_h_d))
                
                for c_idx in range(n_cols):
                    ox0, ox1 = int(round(c_idx * sub_w_o)), int(round((c_idx + 1) * sub_w_o))
                    dx0, dx1 = int(round(c_idx * sub_w_d)), int(round((c_idx + 1) * sub_w_d))
                    
                    cell_o = arr_o[:, oy0:oy1, ox0:ox1]
                    cell_d = arr_d[dy0:dy1, dx0:dx1]
                    if cell_o.shape[1] < 4 or cell_o.shape[2] < 4:
                        continue
                        
                    b1, b2, b3 = cell_o[0], cell_o[1], cell_o[2]
                    b4, b5, b6, b7 = cell_o[3], cell_o[4], cell_o[5], cell_o[6]
                    
                    valid_px = (
                        (b4 > 0) & (b4 < 65530) & (b5 > 0) & (b5 < 65530) &
                        (b6 > 0) & (b6 < 65530) & (b7 > 0) & (b7 < 65530)
                    )
                    if np.mean(valid_px) < 0.50:
                        continue
                        
                    grid_rgb[r_idx, c_idx, 0] = np.clip(np.median(b1[valid_px]) / 50000.0, 0, 1)
                    grid_rgb[r_idx, c_idx, 1] = np.clip(np.median(b2[valid_px]) / 50000.0, 0, 1)
                    grid_rgb[r_idx, c_idx, 2] = np.clip(np.median(b3[valid_px]) / 50000.0, 0, 1)
                    
                    dic_f = calcular_dicionario_features_celula(
                        b1[valid_px], b2[valid_px], b3[valid_px],
                        b4[valid_px] / 10000.0, b5[valid_px] / 10000.0,
                        b6[valid_px] / 10000.0, b7[valid_px] / 10000.0,
                        cell_d, med_rough_def
                    )
                    feats_chunk.append([dic_f[f_name] for f_name in PREDITORES_MODELO])
                    meta_chunk.append((
                        r_idx, c_idx, dic_f["ndvi_median"], dic_f["frac_ndvi_lt_025"],
                        dic_f["frac_ndvi_ge_055"], dic_f["dem_roughness_std"], dic_f["exg_p10"]
                    ))
                    
            if feats_chunk:
                X_chk = np.array(feats_chunk, dtype=np.float32)
                p_chk, s_chk, di_chk = modelo_aoa.predecir_celulas(X_chk)
                
                for (ri, ci, ndvi_m, f_lt25, f_ge55, d_rough, exg10), pv, sv, div in zip(meta_chunk, p_chk, s_chk, di_chk):
                    grid_pred_bruta[ri, ci] = pv
                    grid_std[ri, ci] = sv
                    grid_di[ri, ci] = div
                    
                    eh_flor = (d_rough > LIMIAR_FLORESTA_ROUGHNESS_M) or (f_ge55 > LIMIAR_FLORESTA_FRAC_NDVI55)
                    eh_estr = (ndvi_m < LIMIAR_ESTRADA_NDVI_MEDIAN) or (f_lt25 > LIMIAR_ESTRADA_FRAC_NDVI25) or (exg10 < LIMIAR_ESTRADA_EXG_P10)
                    
                    if eh_flor:
                        grid_dominio[ri, ci] = 2.0
                    elif eh_estr:
                        grid_dominio[ri, ci] = 3.0
                    else:
                        grid_dominio[ri, ci] = 1.0

    # =========================================================================
    # EXPORTAÇÃO DE RASTERS E PAINÉIS PARA CADA ESQUEMA (VOOFOLD E SPATIALBLOCK)
    # =========================================================================
    resumos_esquemas = []
    valid_cells = ~np.isnan(grid_pred_bruta)
    n_total = int(np.sum(valid_cells))
    area_ha = (n_total * (TAMANHO_CELULA_M ** 2)) / 10000.0
    extent_deg = [b_left, b_right, b_bottom, b_top]
    df_p_voo = df_valid[df_valid["voo"] == nome_voo]
    
    n_camp = int(np.sum(grid_dominio == 1.0))
    n_flor = int(np.sum(grid_dominio == 2.0))
    n_estr = int(np.sum(grid_dominio == 3.0))
    pct_camp = 100.0 * n_camp / max(1, n_total)
    pct_flor = 100.0 * n_flor / max(1, n_total)
    pct_estr = 100.0 * n_estr / max(1, n_total)

    for nome_esq, limiar_di in modelo_aoa.limiares_aoa_.items():
        esq_dir = OUTPUT_DIR / nome_esq
        grid_aoa = np.where(valid_cells, (grid_di <= limiar_di).astype(np.float32), np.nan)
        
        grid_pred_filtrada = np.where((grid_dominio == 1.0) & (grid_aoa == 1.0), grid_pred_bruta, np.nan)
        
        # Categorização em 5 Classes de 20% (1: 0-20%, 2: 20-40%, 3: 40-60%, 4: 60-80%, 5: 80-100%)
        grid_cat5 = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        mask_ok = ~np.isnan(grid_pred_filtrada)
        vals_ok = grid_pred_filtrada[mask_ok]
        cats_ok = np.clip(np.floor(vals_ok * 5.0) + 1.0, 1.0, 5.0)
        grid_cat5[mask_ok] = cats_ok
        
        # Salva GeoTIFF de 6 bandas no subdiretório do esquema
        tif_out = esq_dir / "rasters_preditos" / f"mapa_invasao_mascaras_voo{voo_num}.tif"
        transform_grid = from_bounds(b_left, b_bottom, b_right, b_top, n_cols, n_rows)
        with rasterio.open(
            tif_out, "w", driver="GTiff", height=n_rows, width=n_cols, count=6,
            dtype="float32", crs=crs_raster, transform=transform_grid, nodata=np.nan
        ) as dst:
            dst.write(grid_pred_filtrada, 1)
            dst.set_band_description(1, "p_gord_filtrado_campestre_aoa")
            dst.write(grid_cat5, 2)
            dst.set_band_description(2, "classe_invasao_5categorias_20pct")
            dst.write(grid_pred_bruta, 3)
            dst.set_band_description(3, "p_gord_bruto_sem_mascara")
            dst.write(grid_dominio, 4)
            dst.set_band_description(4, "mascara_dominio_1camp_2flor_3estr")
            dst.write(grid_aoa, 5)
            dst.set_band_description(5, "mascara_aoa_1dentro_0fora")
            dst.write(grid_std, 6)
            dst.set_band_description(6, "incerteza_epistemica_rf_std")

        n_camp_aoa = int(np.sum(mask_ok))
        pct_aoa_no_camp = 100.0 * n_camp_aoa / max(1, n_camp)
        inv_media_filt = float(np.nanmean(grid_pred_filtrada)) * 100.0 if n_camp_aoa > 0 else np.nan
        
        # Porcentagem de cada uma das 5 categorias dentro da área campestre mapeada
        pcts_cat = [100.0 * np.sum(grid_cat5 == c) / max(1, n_camp_aoa) for c in [1, 2, 3, 4, 5]]

        # Filtra o desvio-padrão apenas para as células dentro da AOA e do domínio campestre
        grid_std_filter = np.where((grid_dominio == 1.0) & (grid_aoa == 1.0), grid_std, np.nan)

        bg_foot = np.where(valid_cells, 1.0, np.nan)
        cmap_bg = ListedColormap(["#efefef"])
        cmap_bg.set_bad(color="white")

        cmap_inv_a = plt.cm.YlOrRd.copy()
        cmap_inv_a.set_bad(color=(1, 1, 1, 0))

        cmap_std_a = plt.cm.magma.copy()
        cmap_std_a.set_bad(color=(1, 1, 1, 0))

        fig1, ax1 = plt.subplots(1, 3, figsize=(19, 6.4), dpi=300, facecolor="white")

        # (A) Mosaico RGB com marcação das parcelas
        ax1[0].imshow(grid_rgb, extent=extent_deg, origin="upper", aspect="equal")
        if not df_p_voo.empty:
            ax1[0].scatter(
                df_p_voo["lon_wgs84"], df_p_voo["lat_wgs84"],
                facecolors="none", edgecolors="#000000", s=42, linewidth=1.1,
                marker="s", zorder=5, label="Parcelas"
            )
            ax1[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.02))
        ax1[0].set_title(f"(A) Mosaico RGB ({area_ha:.1f} ha)", weight="bold", pad=10)
        estilizar_mapa_limpo(ax1[0])

        # (B) Máscara Estrutural de Domínio
        cmap_dom = ListedColormap(["#a6d96a", "#1b7837", "#8c564b"])
        cmap_dom.set_bad(color="white")
        norm_dom = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap_dom.N)
        ax1[1].imshow(grid_dominio, extent=extent_deg, origin="upper", cmap=cmap_dom, norm=norm_dom, aspect="equal")
        patches_dom = [
            mpatches.Patch(color="#a6d96a", label=f"Domínio Campestre ({pct_camp:.1f}%)"),
            mpatches.Patch(color="#1b7837", label=f"Floresta / Arbóreo ({pct_flor:.1f}%)"),
            mpatches.Patch(color="#8c564b", label=f"Estrada / Solo Exposto ({pct_estr:.1f}%)")
        ]
        ax1[1].legend(
            handles=patches_dom, frameon=False, fontsize=9,
            loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1
        )
        ax1[1].set_title("(B) Máscara Estrutural", weight="bold", pad=10)
        estilizar_mapa_limpo(ax1[1])

        # (C) Filtro Combinado: Campestre + AOA
        grid_comb = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
        grid_comb[(grid_dominio == 1.0) & (grid_aoa == 1.0)] = 1.0
        grid_comb[(grid_dominio == 1.0) & (grid_aoa == 0.0)] = 2.0
        grid_comb[(grid_dominio == 2.0) | (grid_dominio == 3.0)] = 3.0
        cmap_comb = ListedColormap(["#2ca25f", "#fec44f", "#d9d9d9"])
        cmap_comb.set_bad(color="white")
        ax1[2].imshow(
            grid_comb, extent=extent_deg, origin="upper", cmap=cmap_comb,
            norm=BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3), aspect="equal"
        )
        patches_aoa = [
            mpatches.Patch(color="#2ca25f", label=f"Campestre Dentro da AOA ({pct_aoa_no_camp:.1f}%)"),
            mpatches.Patch(color="#fec44f", label=f"Campestre Fora da AOA ({100.0 - pct_aoa_no_camp:.1f}%)"),
            mpatches.Patch(color="#d9d9d9", label=f"Máscara Não-Campestre ({pct_flor + pct_estr:.1f}%)")
        ]
        ax1[2].legend(
            handles=patches_aoa, frameon=False, fontsize=9,
            loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1
        )
        ax1[2].set_title(f"(C) Filtro: Campestre + AOA", weight="bold", pad=10)
        estilizar_mapa_limpo(ax1[2])

        fig1.suptitle(
            f"Máscara Estrutural de Domínio e Área de Aplicabilidade ({nome_esq}) — {nome_voo}",
            weight="bold", y=0.98
        )
        fig1.savefig(
            esq_dir / "figuras_3painel_mascaras" / f"painel_mascaras_voo{voo_num}.png",
            bbox_inches="tight", facecolor="white"
        )
        plt.close(fig1)

        # ---------------------------------------------------------------------
        # PAINEL 2: RGB + Incerteza (AOA) + Predição Gradiente + Categorias
        # ---------------------------------------------------------------------
        fig2, ax2 = plt.subplots(2, 2, figsize=(13.5, 13.0), dpi=300, facecolor="white")
        plt.subplots_adjust(hspace=0.22, wspace=0.12)

        # (A) Mosaico RGB com marcação das parcelas
        ax2[0, 0].imshow(grid_rgb, extent=extent_deg, origin="upper", aspect="equal")
        if not df_p_voo.empty:
            ax2[0, 0].scatter(
                df_p_voo["lon_wgs84"], df_p_voo["lat_wgs84"],
                facecolors="none", edgecolors="#000000", s=38, linewidth=1.0,
                alpha=0.9, zorder=5, marker="s", label="Parcelas"
            )
            ax2[0, 0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.02))
        ax2[0, 0].set_title(f"(A) Mosaico RGB ({area_ha:.1f} ha)", weight="bold", pad=10)
        estilizar_mapa_limpo(ax2[0, 0])

        # (B) Incerteza do Modelo apenas para células de domínio campestre e dentro da AOA
        ax2[0, 1].imshow(bg_foot, extent=extent_deg, origin="upper", cmap=cmap_bg, aspect="equal")
        im_std = ax2[0, 1].imshow(
            grid_std_filter, extent=extent_deg, origin="upper",
            cmap=cmap_std_a, vmin=0, vmax=0.28, aspect="equal"
        )
        cb_std = plt.colorbar(im_std, ax=ax2[0, 1], fraction=0.042, pad=0.03, orientation="horizontal")
        cb_std.set_label("Desvio-Padrão da Predição entre Árvores", size=9)
        cb_std.outline.set_visible(False)
        ax2[0, 1].set_title(f"(B) Incerteza do Modelo", weight="bold", pad=10)
        estilizar_mapa_limpo(ax2[0, 1])

        # (C) Predição Filtrada — Gradiente Contínuo
        ax2[1, 0].imshow(bg_foot, extent=extent_deg, origin="upper", cmap=cmap_bg, aspect="equal")
        im_g = ax2[1, 0].imshow(
            grid_pred_filtrada * 100.0, extent=extent_deg, origin="upper",
            cmap=cmap_inv_a, vmin=0, vmax=100, aspect="equal"
        )
        cb_g = plt.colorbar(im_g, ax=ax2[1, 0], fraction=0.042, pad=0.03, orientation="horizontal")
        cb_g.set_label("Grau de Invasão Predito (%)", size=9)
        cb_g.outline.set_visible(False)
        ax2[1, 0].set_title("(C) Predição Filtrada — Gradiente", weight="bold", pad=10)
        estilizar_mapa_limpo(ax2[1, 0])

        # (D) Predição Filtrada — 5 Categorias de 20%
        ax2[1, 1].imshow(bg_foot, extent=extent_deg, origin="upper", cmap=cmap_bg, aspect="equal")
        cores_5cat = list(plt.colormaps["tab10"].colors[:5])
        cmap_5cat = ListedColormap(cores_5cat)
        cmap_5cat.set_bad(color=(1, 1, 1, 0))
        norm_5cat = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_5cat.N)

        ax2[1, 1].imshow(grid_cat5, extent=extent_deg, origin="upper", cmap=cmap_5cat, norm=norm_5cat, aspect="equal")
        labels_5cat = [
            f"0% a 20% ({pcts_cat[0]:.1f}%)",
            f"20% a 40% ({pcts_cat[1]:.1f}%)",
            f"40% a 60% ({pcts_cat[2]:.1f}%)",
            f"60% a 80% ({pcts_cat[3]:.1f}%)",
            f"80% a 100% ({pcts_cat[4]:.1f}%)"
        ]
        patches_5cat = [mpatches.Patch(color=c, label=l) for c, l in zip(cores_5cat, labels_5cat)]
        patches_5cat.append(mpatches.Patch(color="#efefef", label="Não-Campestre / Fora AOA"))
        ax2[1, 1].legend(
            handles=patches_5cat, frameon=False, fontsize=9,
            loc="upper center", bbox_to_anchor=(0.5, -0.02),
            ncol=2, columnspacing=1.0, handletextpad=0.5
        )
        ax2[1, 1].set_title("(D) Predição Filtrada — Categorias", weight="bold", pad=10)
        estilizar_mapa_limpo(ax2[1, 1])

        fig2.suptitle(
            f"Predição Espacial e Incerteza do Modelo ({nome_esq}) — {nome_voo}",
            weight="bold", y=0.95
        )
        fig2.savefig(
            esq_dir / "figuras_4painel_predicoes" / f"painel_predicoes_voo{voo_num}.png",
            bbox_inches="tight", facecolor="white"
        )
        plt.close(fig2)

        resumos_esquemas.append({
            "Esquema": nome_esq,
            "Voo": nome_voo,
            "Area_Total_ha": round(area_ha, 2),
            "Dominio_Campestre_Pct": round(pct_camp, 1),
            "Mascara_Floresta_Pct": round(pct_flor, 1),
            "Mascara_Estrada_Pct": round(pct_estr, 1),
            "AOA_Dentro_do_Campestre_Pct": round(pct_aoa_no_camp, 1),
            "Invasao_Media_Filtrada_Pct": round(inv_media_filt, 1),
            "Cat1_0a20_Pct": round(pcts_cat[0], 1),
            "Cat2_20a40_Pct": round(pcts_cat[1], 1),
            "Cat3_40a60_Pct": round(pcts_cat[2], 1),
            "Cat4_60a80_Pct": round(pcts_cat[3], 1),
            "Cat5_80a100_Pct": round(pcts_cat[4], 1),
            "Arquivo_GeoTIFF": tif_out.name
        })

    dt = time.time() - t0
    logging.info("  [%s finalizado em %.1fs] Painéis de mapas salvos em VooFold/ e SpatialBlock/.", nome_voo, dt)
    return resumos_esquemas


# =============================================================================
# 6. FLUXO PRINCIPAL
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Mapeamento Espacial com Subdiretórios VooFold e SpatialBlock")
    parser.add_argument("--voo", type=int, choices=[1, 2, 3, 4, 5, 6], default=None,
                        help="Número do voo (1 a 6). Se omitido, processa todos os 6 voos.")
    args = parser.parse_args()
    
    setup_environment()
    
    # Localiza e carrega dataset
    cands = [DATASET_PATH, BASE_DIR / "dataset_modelagem_curado.csv"]
    caminho_ds = next((p for p in cands if p.exists()), None)
    if caminho_ds is None:
        logging.error("Dataset não encontrado!")
        sys.exit(1)
        
    df = pd.read_csv(caminho_ds)
    df["soma_proporcoes"] = df[["p_gord", "p_nat", "p_solo", "p_outros"]].sum(axis=1)
    df_valid = df[(df["soma_proporcoes"] - 1.0).abs() <= TOLERANCIA_SOMA].copy().reset_index(drop=True)
    
    df_coords = extrair_coordenadas_reais_shp_puro(SHP_PATH)
    if df_coords is not None:
        df_valid = df_valid.merge(df_coords, on="id_parcela", how="left")
    else:
        df_valid["x_utm"] = np.arange(len(df_valid)) * 50.0
        df_valid["y_utm"] = np.arange(len(df_valid)) * 50.0
        df_valid["lon_wgs84"] = -47.42
        df_valid["lat_wgs84"] = -13.84
        
    km = KMeans(n_clusters=N_BLOCOS_ESPACIAIS, random_state=42, n_init=20)
    df_valid["bloco_espacial"] = [f"Bloco {b+1}" for b in km.fit_predict(df_valid[["x_utm", "y_utm"]])]
    
    # Treina Modelo e calibra AOA para VooFold e SpatialBlock
    modelo_aoa = ModeloMapeamentoAOA(PREDITORES_MODELO, HIPERPARAMETROS_RF).fit(df_valid)
    
    voos_exec = [args.voo] if args.voo is not None else [1, 2, 3, 4, 5, 6]
    todos_resumos = []
    for v_num in voos_exec:
        res_v = processar_e_renderizar_voo(v_num, MAPEAMENTO_VOOS[v_num], df_valid, modelo_aoa)
        todos_resumos.extend(res_v)
        
    if todos_resumos:
        df_res_all = pd.DataFrame(todos_resumos)
        for nome_esq in ["VooFold", "SpatialBlock"]:
            df_sub = df_res_all[df_res_all["Esquema"] == nome_esq].copy()
            df_sub.to_csv(OUTPUT_DIR / nome_esq / "resumo_mapeamento_e_categorias.csv", index=False, encoding="utf-8")
            
    logging.info("Mapeamento concluído com sucesso! Verifique '%s'.", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()