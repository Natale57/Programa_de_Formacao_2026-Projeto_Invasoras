import sys
import re
import json
import struct
import logging
import warnings
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm
from scipy.spatial.distance import cdist
import pyproj
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error,
    roc_auc_score,
    roc_curve,
    fbeta_score,
    recall_score,
    accuracy_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# Estilizacao
sns.set_theme(style="white")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "figure.titlesize": 13.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

# =============================================================================
# 1. PAINEL DE CONFIGURAÇÃO
# =============================================================================
# Nome identificador do experimento
NOME_MODELO = "RF_Campeao_17_Baseline_5VarsIII"

# Lista de Preditores Escolhidos
PREDITORES_MODELO = sorted([
    "rgri_rcvq",
    "exg_p10",
    "ari2_p90",
    "dem_roughness_std",
    "rgri_skew"
])

# Hiperparâmetros do Random Forest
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

# Parâmetros de Validação, Limiares Operacionais e Bootstrap
N_BLOCOS_ESPACIAIS = 5          # Número de blocos geográficos para o SpatialBlock CV
LIMIAR_INVASAO_BINARIA = 0.50   # >= 50% de cobertura define célula/parcela invadida
N_BOOTSTRAP = 5000              # Número de reamostragens para IC de 95%
TOLERANCIA_SOMA_PARCELA = 0.015 # Filtro de integridade das parcelas (soma = 1.0 +- 0.015)
CRS_METRICO = "EPSG:31983"      # SIRGAS 2000 / UTM Zone 23S

# Caminhos
BASE_DIR = Path(".")
DATASET_PATH = BASE_DIR / "features_output" / "dataset_modelagem_curado.csv"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
OUTPUT_DIR = BASE_DIR / "modelo_campeao_output"


# =============================================================================
# 2. FUNÇÕES AUXILIARES E CARREGAMENTO DE DADOS
# =============================================================================
def setup_environment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "VooFold" / "figuras").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "SpatialBlock" / "figuras").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "modelos_salvos").mkdir(parents=True, exist_ok=True)
    
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
        
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_modelo_campeao.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente inicializado em: %s", OUTPUT_DIR.resolve())
    logging.info("Preditores: %s", PREDITORES_MODELO)


def limpar_eixo_grafico(ax, manter_espinhas_inferiores=True):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not manter_espinhas_inferiores:
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")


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


def carregar_dados_validos():
    cands = [
        DATASET_PATH,
        BASE_DIR / "dataset_modelagem_curado.csv",
        BASE_DIR / "features_output" / "dataset_modelagem_curado_v2.csv"
    ]
    caminho_encontrado = next((p for p in cands if p.exists()), None)
    if caminho_encontrado is None:
        logging.error("Arquivo dataset_modelagem_curado.csv não encontrado!")
        sys.exit(1)
        
    df = pd.read_csv(caminho_encontrado)
    faltantes = [f for f in PREDITORES_MODELO if f not in df.columns]
    if faltantes:
        logging.error("Preditores ausentes no dataset: %s", faltantes)
        sys.exit(1)
        
    cols_prop = ["p_gord", "p_nat", "p_solo", "p_outros"]
    df["soma_proporcoes"] = df[cols_prop].sum(axis=1)
    df["erro_soma"] = (df["soma_proporcoes"] - 1.0).abs()
    df_valid = df[df["erro_soma"] <= TOLERANCIA_SOMA_PARCELA].copy().reset_index(drop=True)
    
    df_coords = extrair_coordenadas_reais_shp_puro(SHP_PATH)
    if df_coords is not None:
        df_valid = df_valid.merge(df_coords, on="id_parcela", how="left")
    elif "x_utm" not in df_valid.columns:
        df_valid["x_utm"] = np.arange(len(df_valid)) * 50.0
        df_valid["y_utm"] = np.arange(len(df_valid)) * 50.0
        
    km = KMeans(n_clusters=N_BLOCOS_ESPACIAIS, random_state=42, n_init=20)
    df_valid["bloco_espacial"] = [f"Bloco {b+1}" for b in km.fit_predict(df_valid[["x_utm", "y_utm"]])]
    
    logging.info("Dataset carregado com %d parcelas válidas.", len(df_valid))
    return df_valid


# =============================================================================
# 3. MÉTRICAS DE AVALIAÇÃO, RISCO DE SUBESTIMAÇÃO E BOOTSTRAP
# =============================================================================
def calcular_lins_ccc(y_true, y_pred):
    m_true, m_pred = np.mean(y_true), np.mean(y_pred)
    v_true, v_pred = np.var(y_true), np.var(y_pred)
    cov = np.mean((y_true - m_true) * (y_pred - m_pred))
    return float((2.0 * cov) / (v_true + v_pred + (m_true - m_pred) ** 2 + 1e-12))


def calcular_morans_i_residuos(residuos, coords_xy, k_vizinhos=5):
    n = len(residuos)
    dist_mat = cdist(coords_xy, coords_xy)
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        idx_near = np.argsort(dist_mat[i])[1:k_vizinhos+1]
        for j in idx_near:
            W[i, j] = 1.0 / (dist_mat[i, j] + 1.0)
    row_sums = W.sum(axis=1, keepdims=True)
    W = np.where(row_sums > 0, W / row_sums, 0.0)
    z = residuos - np.mean(residuos)
    moran_i = float((n * np.sum(W * np.outer(z, z))) / (W.sum() * np.sum(z ** 2) + 1e-12))
    ei = -1.0 / (n - 1)
    z_score = (moran_i - ei) / np.sqrt(1.0 / (n - 1))
    p_val = float(2.0 * (1.0 - norm.cdf(abs(z_score))))
    return round(moran_i, 4), round(p_val, 4)


def calcular_tabela_limiares_5pct(y_true, y_pred, limiar_real=0.50):
    """
    Gera a tabela operacional completa de 0% a 100% em intervalos de 5% contendo:
    TP, TN, FP, FN, Precisao, Recall, Especificidade, F1, F2, Acuracia e Youden_J.
    """
    y_bin = (y_true >= limiar_real).astype(int)
    linhas = []
    for corte_pct in range(0, 105, 5):
        th = corte_pct / 100.0
        yp_bin = (y_pred >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_bin, yp_bin, labels=[0, 1]).ravel()
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        acc = (tp + tn) / len(y_bin)
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f2 = (5.0 * prec * rec) / (4.0 * prec + rec) if (4.0 * prec + rec) > 0 else 0.0
        youden_j = rec + spec - 1.0
        
        linhas.append({
            "Limiar_Corte_Pct": corte_pct,
            "Limiar_Decimal": round(th, 2),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Precisao": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "Especificidade": round(float(spec), 4),
            "F1": round(float(f1), 4),
            "F2": round(float(f2), 4),
            "Acuracia": round(float(acc), 4),
            "Youden_J": round(float(youden_j), 4)
        })
    return pd.DataFrame(linhas)


def avaliar_risco_subestimacao(y_true, y_pred, threshold_youden):
    """
    Calcula métricas direcionadas ao risco assimétrico onde SUBESTIMAR a invasão
    é mais grave do que superestimar:
      - Bias_MBE_Pct: Viés médio com sinal (Predito - Real). Negativo indica subestimação média.
      - MUE_Erro_Medio_Subestimacao_Pct: Média de max(0, Real - Predito) em pontos percentuais.
      - MOE_Erro_Medio_Superestimacao_Pct: Média de max(0, Predito - Real) em pontos percentuais.
      - Taxa_Subestimacao_Total_Pct: % de parcelas onde Predito < Real.
      - Taxa_Subestimacao_Critica_gt15pct: % de parcelas subestimadas em mais de 15 p.p.
      - FNR_Falsos_Negativos_Corte50_Pct: Taxa de Falsos Negativos (1 - Recall) no corte padrão de 50%.
      - FNR_Falsos_Negativos_CorteYouden_Pct: Taxa de Falsos Negativos (1 - Recall) no corte ótimo de Youden.
    """
    diff_pred_menos_obs = y_pred - y_true
    subestimacao = np.maximum(0.0, y_true - y_pred)
    superestimacao = np.maximum(0.0, y_pred - y_true)
    
    y_bin50 = (y_true >= LIMIAR_INVASAO_BINARIA).astype(int)
    rec_50 = recall_score(y_bin50, (y_pred >= 0.50).astype(int), zero_division=0)
    rec_youden = recall_score(y_bin50, (y_pred >= threshold_youden).astype(int), zero_division=0)
    
    return {
        "Bias_MBE_Pct": round(float(np.mean(diff_pred_menos_obs)) * 100.0, 2),
        "MUE_Erro_Medio_Subestimacao_Pct": round(float(np.mean(subestimacao)) * 100.0, 2),
        "MOE_Erro_Medio_Superestimacao_Pct": round(float(np.mean(superestimacao)) * 100.0, 2),
        "Taxa_Subestimacao_Total_Pct": round(float(np.mean(y_pred < y_true)) * 100.0, 1),
        "Taxa_Subestimacao_Critica_gt15pct": round(float(np.mean((y_true - y_pred) > 0.15)) * 100.0, 1),
        "FNR_Falsos_Negativos_Corte50_Pct": round((1.0 - float(rec_50)) * 100.0, 1),
        "FNR_Falsos_Negativos_CorteYouden_Pct": round((1.0 - float(rec_youden)) * 100.0, 1)
    }


def calcular_bootstrap_ics(y_true, y_pred, grupos, threshold_youden, n_boot=2000, seed=42):
    """
    Calcula Intervalos de Confiança (95%) via Bootstrap sobre as predições Out-of-Fold:
      1. Bootstrap por Parcela: reamostra as 47 parcelas com reposição.
      2. Bootstrap por Grupo/Cluster: reamostra os voos/blocos inteiros.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    unique_groups = np.unique(grupos)
    
    def extrair_metricas_amostra(yb, pb):
        y_bin = (yb >= LIMIAR_INVASAO_BINARIA).astype(int)
        if len(np.unique(y_bin)) < 2 or np.var(yb) < 1e-8:
            return None
        yp_50 = (pb >= 0.50).astype(int)
        yp_yd = (pb >= threshold_youden).astype(int)
        
        tn50, fp50, fn50, tp50 = confusion_matrix(y_bin, yp_50, labels=[0, 1]).ravel()
        spec_50 = tn50 / (tn50 + fp50) if (tn50 + fp50) > 0 else 0.0
        
        tnyd, fpyd, fnyd, tpyd = confusion_matrix(y_bin, yp_yd, labels=[0, 1]).ravel()
        spec_yd = tnyd / (tnyd + fpyd) if (tnyd + fpyd) > 0 else 0.0
        
        return {
            "R2_CV": r2_score(yb, pb),
            "RMSE": root_mean_squared_error(yb, pb),
            "MAE": mean_absolute_error(yb, pb),
            "Lins_CCC": calcular_lins_ccc(yb, pb),
            "ROC_AUC_50pct": roc_auc_score(y_bin, pb),
            "Recall_Corte50": recall_score(y_bin, yp_50, zero_division=0),
            "Especificidade_Corte50": spec_50,
            "F2_Corte50": fbeta_score(y_bin, yp_50, beta=2, zero_division=0),
            "Recall_CorteYouden": recall_score(y_bin, yp_yd, zero_division=0),
            "Especificidade_CorteYouden": spec_yd,
            "F2_CorteYouden": fbeta_score(y_bin, yp_yd, beta=2, zero_division=0),
            "Acuracia_CorteYouden": accuracy_score(y_bin, yp_yd)
        }

    base_vals = extrair_metricas_amostra(y_true, y_pred)
    
    # 1. Bootstrap por Parcela
    res_parcela = {k: [] for k in base_vals}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m_b = extrair_metricas_amostra(y_true[idx], y_pred[idx])
        if m_b is not None:
            for k, v in m_b.items():
                res_parcela[k].append(v)
                
    # 2. Bootstrap por Grupo (Cluster / Voo / Bloco)
    res_grupo = {k: [] for k in base_vals}
    for _ in range(n_boot):
        sampled_g = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx_g = np.concatenate([np.where(grupos == g)[0] for g in sampled_g])
        m_g = extrair_metricas_amostra(y_true[idx_g], y_pred[idx_g])
        if m_g is not None:
            for k, v in m_g.items():
                res_grupo[k].append(v)
                
    linhas_ic = []
    for k, val_obs in base_vals.items():
        p_low, p_high = np.percentile(res_parcela[k], [2.5, 97.5])
        g_low, g_high = np.percentile(res_grupo[k], [2.5, 97.5])
        linhas_ic.append({
            "Metrica": k,
            "Valor_Observado_OOF": round(float(val_obs), 4),
            "IC95_Parcela_Inf": round(float(p_low), 4),
            "IC95_Parcela_Sup": round(float(p_high), 4),
            "IC95_Parcela_Formatado": f"[{p_low:.3f}, {p_high:.3f}]",
            "IC95_Grupo_Inf": round(float(g_low), 4),
            "IC95_Grupo_Sup": round(float(g_high), 4),
            "IC95_Grupo_Formatado": f"[{g_low:.3f}, {g_high:.3f}]"
        })
    return pd.DataFrame(linhas_ic)


def avaliar_desempenho_por_faixas(y_true, y_pred, passo_pct=10):
    """Avalia erro e viés do modelo em cada faixa percentual de cobertura."""
    limites = np.arange(0, 100 + passo_pct, passo_pct) / 100.0
    registros_faixas = []
    
    for i in range(len(limites) - 1):
        low, high = limites[i], limites[i+1]
        label_faixa = f"{int(round(low*100))}% a {int(round(high*100))}%"
        mask = ((y_true >= low) & (y_true <= high + 1e-6)) if (i == len(limites) - 2) else ((y_true >= low) & (y_true < high))
        n_p = int(np.sum(mask))
        if n_p > 0:
            yt_sub, yp_sub = y_true[mask], y_pred[mask]
            erros_abs = np.abs(yt_sub - yp_sub)
            registros_faixas.append({
                "Faixa_Invasao": label_faixa,
                "N_Parcelas": n_p,
                "Media_Real_Pct": round(float(np.mean(yt_sub)) * 100.0, 1),
                "Media_Predita_Pct": round(float(np.mean(yp_sub)) * 100.0, 1),
                "MAE_Pct": round(float(np.mean(erros_abs)) * 100.0, 2),
                "RMSE_Pct": round(float(root_mean_squared_error(yt_sub, yp_sub)) * 100.0, 2),
                "Bias_MBE_Pct": round(float(np.mean(yp_sub - yt_sub)) * 100.0, 2),
                "Acerto_Erro_le_15pct": round(float(np.mean(erros_abs <= 0.15)) * 100.0, 1),
                "Acerto_Erro_le_20pct": round(float(np.mean(erros_abs <= 0.20)) * 100.0, 1)
            })
        else:
            registros_faixas.append({
                "Faixa_Invasao": label_faixa, "N_Parcelas": 0,
                "Media_Real_Pct": np.nan, "Media_Predita_Pct": np.nan,
                "MAE_Pct": np.nan, "RMSE_Pct": np.nan, "Bias_MBE_Pct": np.nan,
                "Acerto_Erro_le_15pct": np.nan, "Acerto_Erro_le_20pct": np.nan
            })
    return pd.DataFrame(registros_faixas)


# =============================================================================
# 4. EXECUÇÃO E GERAÇÃO DE GRÁFICOS POR ESQUEMA (VOOFOLD E SPATIALBLOCK)
# =============================================================================
def executar_esquema_validacao(df_valid, nome_esquema, col_grupo, modelo_base, df_importance):
    subdir = OUTPUT_DIR / nome_esquema
    fig_dir = subdir / "figuras"
    subdir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    X = df_valid[PREDITORES_MODELO].values
    y = df_valid["p_gord"].values
    grupos = df_valid[col_grupo].values
    coords_xy = df_valid[["x_utm", "y_utm"]].values
    
    n_splits = len(np.unique(grupos))
    gkf = GroupKFold(n_splits=n_splits)
    
    preds_oof = np.zeros_like(y)
    incerteza_oof = np.zeros_like(y)
    r2_treino_lista = []
    metricas_folds = []
    
    logging.info(">>> Executando %s (%d grupos pela coluna '%s')...", nome_esquema, n_splits, col_grupo)
    
    for fold_idx, (tr, te) in enumerate(gkf.split(X, y, groups=grupos), start=1):
        nome_grupo_teste = str(grupos[te][0])
        rf_fold = clone(modelo_base)
        rf_fold.fit(X[tr], y[tr])
        
        preds_trees = np.array([t.predict(X[te]) for t in rf_fold.estimators_])
        p_te = np.clip(rf_fold.predict(X[te]), 0.0, 1.0)
        preds_oof[te] = p_te
        incerteza_oof[te] = np.std(preds_trees, axis=0)
        
        p_tr = np.clip(rf_fold.predict(X[tr]), 0.0, 1.0)
        r2_tr = float(r2_score(y[tr], p_tr))
        r2_treino_lista.append(r2_tr)
        
        rmse_f = float(root_mean_squared_error(y[te], p_te))
        mae_f = float(mean_absolute_error(y[te], p_te))
        bias_f = float(np.mean(p_te - y[te]))
        r2_f = float(r2_score(y[te], p_te)) if len(te) > 2 else np.nan
        
        metricas_folds.append({
            "Rodada_Fold": fold_idx,
            "Grupo_Teste": nome_grupo_teste,
            "N_Parcelas_Teste": int(len(te)),
            "Media_Real_Grupo": round(float(np.mean(y[te])), 4),
            "Media_Predita_Grupo": round(float(np.mean(p_te)), 4),
            "RMSE_Grupo": round(rmse_f, 4),
            "MAE_Grupo": round(mae_f, 4),
            "Bias_MBE_Grupo": round(bias_f, 4),
            "R2_Grupo": round(r2_f, 4) if not np.isnan(r2_f) else np.nan,
            "R2_Treino_InFold": round(r2_tr, 4)
        })
        
    df_folds = pd.DataFrame(metricas_folds).sort_values("Grupo_Teste").reset_index(drop=True)
    df_folds.to_csv(subdir / "metricas_por_fold.csv", index=False, encoding="utf-8")
    
    # Tabela de predições por parcela
    df_preds = df_valid[["id_parcela", "voo", "bloco_espacial", "x_utm", "y_utm", "p_gord", "p_nat", "p_solo"] + PREDITORES_MODELO].copy()
    df_preds["p_gord_predito"] = np.round(preds_oof, 4)
    df_preds["residuo_obs_menos_pred"] = np.round(y - preds_oof, 4)
    df_preds["erro_absoluto"] = np.round(np.abs(y - preds_oof), 4)
    df_preds["incerteza_rf_std"] = np.round(incerteza_oof, 4)
    df_preds.to_csv(subdir / "predicoes_parcelas.csv", index=False, encoding="utf-8")
    
    # Métricas Globais
    r2_glob = float(r2_score(y, preds_oof))
    rmse_glob = float(root_mean_squared_error(y, preds_oof))
    mae_glob = float(mean_absolute_error(y, preds_oof))
    mbe_glob = float(np.mean(preds_oof - y))
    r_p = float(np.corrcoef(y, preds_oof)[0, 1])
    rho_s = float(spearmanr(y, preds_oof).statistic)
    ccc_glob = calcular_lins_ccc(y, preds_oof)
    rpd_glob = float(np.std(y, ddof=1) / (rmse_glob + 1e-12))
    moran_i, moran_p = calcular_morans_i_residuos(y - preds_oof, coords_xy)
    gap_r2 = float(np.mean(r2_treino_lista) - r2_glob)
    
    # Métricas Operacionais em >= 50% de Invasão + Ponto Ótimo de Youden
    y_bin50 = (y >= LIMIAR_INVASAO_BINARIA).astype(int)
    auc_50 = float(roc_auc_score(y_bin50, preds_oof))
    fpr, tpr, thresholds_roc = roc_curve(y_bin50, preds_oof)
    youden_j_curve = tpr - fpr
    idx_youden = int(np.argmax(youden_j_curve))
    thresh_youden = float(thresholds_roc[idx_youden])
    
    # Tabela completa a cada 5% de corte
    df_limiares_5 = calcular_tabela_limiares_5pct(y, preds_oof, limiar_real=LIMIAR_INVASAO_BINARIA)
    df_limiares_5.to_csv(subdir / "metricas_por_limiar_5pct.csv", index=False, encoding="utf-8")
    
    # Métricas no corte padrão (50%) e no corte ótimo de Youden
    row_50 = df_limiares_5[df_limiares_5["Limiar_Corte_Pct"] == 50].iloc[0]
    yp_yd = (preds_oof >= thresh_youden).astype(int)
    tn_yd, fp_yd, fn_yd, tp_yd = confusion_matrix(y_bin50, yp_yd, labels=[0, 1]).ravel()
    rec_yd = recall_score(y_bin50, yp_yd, zero_division=0)
    spec_yd = tn_yd / (tn_yd + fp_yd) if (tn_yd + fp_yd) > 0 else 0.0
    f2_yd = fbeta_score(y_bin50, yp_yd, beta=2, zero_division=0)
    acc_yd = accuracy_score(y_bin50, yp_yd)
    
    # Risco assimétrico de subestimação
    risco_sub = avaliar_risco_subestimacao(y, preds_oof, thresh_youden)
    pd.DataFrame([risco_sub]).to_csv(subdir / "auditoria_risco_subestimacao.csv", index=False, encoding="utf-8")
    
    # Intervalos de Confiança Bootstrap (95%)
    df_boot = calcular_bootstrap_ics(y, preds_oof, grupos, thresh_youden, n_boot=N_BOOTSTRAP, seed=42)
    df_boot.to_csv(subdir / "intervalos_confianca_bootstrap.csv", index=False, encoding="utf-8")
    
    dict_globais = {
        "Esquema_CV": nome_esquema,
        "Modelo": NOME_MODELO,
        "N_Parcelas": len(df_valid),
        "RMSE": round(rmse_glob, 4),
        "MAE": round(mae_glob, 4),
        "R2_CV": round(r2_glob, 4),
        "Lins_CCC": round(ccc_glob, 4),
        "Pearson_r": round(r_p, 4),
        "Spearman_rho": round(rho_s, 4),
        "Bias_MBE": round(mbe_glob, 4),
        "RPD": round(rpd_glob, 4),
        "ROC_AUC_Invasao_50pct": round(auc_50, 4),
        "Corte_Otimo_Youden_Pct": round(thresh_youden * 100.0, 1),
        "Youden_J_Max": round(float(youden_j_curve[idx_youden]), 4),
        "Recall_Corte50": row_50["Recall"],
        "Especificidade_Corte50": row_50["Especificidade"],
        "F2_Corte50": row_50["F2"],
        "Acuracia_Corte50": row_50["Acuracia"],
        "Recall_CorteYouden": round(float(rec_yd), 4),
        "Especificidade_CorteYouden": round(float(spec_yd), 4),
        "F2_CorteYouden": round(float(f2_yd), 4),
        "Acuracia_CorteYouden": round(float(acc_yd), 4),
        "R2_Treino_Medio": round(float(np.mean(r2_treino_lista)), 4),
        "Gap_Overfit_R2": round(gap_r2, 4),
        "Morans_I_Residuos": moran_i,
        "Morans_p_valor": moran_p
    }
    pd.DataFrame([dict_globais]).to_csv(subdir / "metricas_globais.csv", index=False, encoding="utf-8")
    
    df_faixas_10 = avaliar_desempenho_por_faixas(y, preds_oof, passo_pct=10)
    df_faixas_20 = avaliar_desempenho_por_faixas(y, preds_oof, passo_pct=20)
    df_faixas_10.to_csv(subdir / "acuracia_por_faixa_10pct.csv", index=False, encoding="utf-8")
    df_faixas_20.to_csv(subdir / "acuracia_por_faixa_20pct.csv", index=False, encoding="utf-8")
    
    
    
    # =========================================================================
    # GERAÇÃO DAS FIGURAS DIAGNÓSTICAS
    # =========================================================================
    # -------------------------------------------------------------------------
    # Predito vs. Observado com Linha 1:1
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.8, 6.2), dpi=300)
    sns.scatterplot(
        data=df_preds, x="p_gord", y="p_gord_predito", hue=col_grupo,
        palette="tab10", s=75, alpha=0.9, edgecolor="black", linewidth=0.5, ax=ax
    )
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.3, label="Linha 1:1 Ideal")
    sns.regplot(data=df_preds, x="p_gord", y="p_gord_predito", scatter=False, ax=ax,
                color="#d95f02", line_kws={"linewidth": 1.6, "label": "Ajuste Linear OOF"})
    
    ax.set_title(
        f"Observado vs. Predito ({nome_esquema})\n"
        f"R² = {r2_glob:.3f} | RMSE = {rmse_glob:.3f} | MAE = {mae_glob:.3f} | CCC = {ccc_glob:.3f}",
        weight="bold", pad=12
    )
    ax.set_xlabel("Proporção Observada em Campo (p_gord)")
    ax.set_ylabel("Proporção Predita Out-of-Fold")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    limpar_eixo_grafico(ax)
    fig.savefig(fig_dir / "observado_vs_predito.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Importância dos Preditores
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)
    df_imp_s = df_importance.sort_values("Perm_Drop_R2_Mean", ascending=True)
    
    axes[0].barh(df_imp_s["Feature"], df_imp_s["Perm_Drop_R2_Mean"], xerr=df_imp_s["Perm_Drop_R2_Std"],
                 color="#2ca02c", alpha=0.85, height=0.6)
    axes[0].set_title("Importância por Permutação (Queda R²)", weight="bold")
    axes[0].set_xlabel("Redução no R²")
    limpar_eixo_grafico(axes[0])
    
    axes[1].barh(df_imp_s["Feature"], df_imp_s["MDI_Importance"], color="#1f77b4", alpha=0.85, height=0.6)
    axes[1].set_title("Importância MDI (Redução de Impureza)", weight="bold")
    axes[1].set_xlabel("Importância Relativa")
    axes[1].set_yticks([])
    limpar_eixo_grafico(axes[1])
    
    cores_r = ["#d95f02" if v < 0 else "#2b5c8f" for v in df_imp_s["Pearson_r"]]
    axes[2].barh(df_imp_s["Feature"], df_imp_s["Pearson_r"], color=cores_r, alpha=0.85, height=0.6)
    axes[2].axvline(0, color="black", linestyle="--", linewidth=0.9)
    axes[2].set_title("Correlação Linear com p_gord (r)", weight="bold")
    axes[2].set_xlabel("Pearson r")
    axes[2].set_yticks([])
    limpar_eixo_grafico(axes[2])
    
    fig.suptitle(f"Importância das Variáveis — {NOME_MODELO}", weight="bold", y=1.03)
    fig.savefig(fig_dir / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Mapa Espacial de Distribuição por Voos/Blocos e Resíduos
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300)
    sns.scatterplot(
        data=df_preds, x="x_utm", y="y_utm", hue="bloco_espacial", style="voo",
        s=95, palette="tab10", ax=axes[0]
    )
    axes[0].set_title("(A) Distribuição das Parcelas (Blocos e Voos)", weight="bold")
    axes[0].legend(frameon=False, loc="best", fontsize=8)
    axes[0].grid(False)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
        
    sc_p = axes[1].scatter(
        df_preds["x_utm"], df_preds["y_utm"], c=df_preds["p_gord_predito"],
        cmap="YlOrRd", vmin=0, vmax=1, s=95, edgecolors="black", linewidth=0.6, marker="s"
    )
    cb_p = plt.colorbar(sc_p, ax=axes[1], fraction=0.045, pad=0.03, orientation="horizontal")
    cb_p.set_label("p_gord Predito (0 a 1)")
    cb_p.outline.set_visible(False)
    axes[1].set_title(f"(B) Predição Out-of-Fold ({nome_esquema})", weight="bold")
    axes[1].grid(False)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    
    sc_r = axes[2].scatter(
        df_preds["x_utm"], df_preds["y_utm"], c=df_preds["residuo_obs_menos_pred"],
        cmap="coolwarm", vmin=-0.40, vmax=0.40, s=95, edgecolors="black", linewidth=0.6, marker="s"
    )
    cb_r = plt.colorbar(sc_r, ax=axes[2], fraction=0.045, pad=0.03, orientation="horizontal")
    cb_r.set_label("Resíduo (Observado - Predito)")
    cb_r.outline.set_visible(False)
    axes[2].set_title(f"(C) Resíduos Espaciais (Moran I={moran_i:.2f}, p={moran_p:.2f})", weight="bold")
    axes[2].grid(False)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")
    
    fig.savefig(fig_dir / "mapa_espacial_parcelas_residuos.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Homocedasticidade e Distribuição dos Resíduos
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    axes[0].scatter(
        df_preds["p_gord_predito"], df_preds["residuo_obs_menos_pred"],
        color="#2b5c8f", s=60, alpha=0.85, edgecolors="black", linewidth=0.5
    )
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1.2, label="Erro Zero")
    axes[0].set_title("Homocedasticidade: Resíduos vs. Valores Preditos", weight="bold")
    axes[0].set_xlabel("p_gord Predito")
    axes[0].set_ylabel("Resíduo (Observado - Predito)")
    axes[0].legend(frameon=False)
    limpar_eixo_grafico(axes[0])
    
    sns.histplot(df_preds["residuo_obs_menos_pred"], kde=True, bins=12, color="#2b5c8f", ax=axes[1], alpha=0.4)
    axes[1].axvline(mbe_glob, color="#d95f02", linestyle="-", linewidth=1.5, label=f"Viés Médio ({mbe_glob:+.4f})")
    axes[1].set_title("Distribuição e Simetria dos Resíduos", weight="bold")
    axes[1].set_xlabel("Resíduo (Observado - Predito)")
    axes[1].set_ylabel("Contagem de Parcelas")
    axes[1].legend(frameon=False, loc="upper right")
    limpar_eixo_grafico(axes[1])
    
    fig.savefig(fig_dir / "homocedasticidade_residuos.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Curva ROC-AUC (>= 50%) com Youden + Curvas F2/Recall/Spec/Acc (TODO: Vou tirar isso provavelmente. Ficou confuso, mas vou deixando por enquanto)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), dpi=300)
    
    # (A) Curva ROC-AUC para Invasão >= 50% + Ponto Ótimo de Youden
    axes[0].plot(fpr, tpr, color="#2ca02c", linewidth=2.2, label=f"Curva ROC (AUC = {auc_50:.3f})")
    axes[0].fill_between(fpr, tpr, alpha=0.10, color="#2ca02c")
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Aleatório (0.50)")
    
    # Destaca o Ponto Ótimo de Youden
    axes[0].scatter(
        [fpr[idx_youden]], [tpr[idx_youden]], color="#e41a1c", s=95, zorder=6,
        edgecolors="black", linewidth=1.0,
        label=f"Corte Youden ({thresh_youden*100:.1f}%)\nRecall={tpr[idx_youden]:.2f} | Spec={1-fpr[idx_youden]:.2f}"
    )
    axes[0].plot([fpr[idx_youden], fpr[idx_youden]], [fpr[idx_youden], tpr[idx_youden]],
                 color="#e41a1c", linestyle=":", linewidth=1.3)
    axes[0].set_title("(A) Curva ROC — Invasão >= 50%", weight="bold")
    axes[0].set_xlabel("1 - Especificidade (Taxa Falsos Positivos)")
    axes[0].set_ylabel("Recall (Taxa Verdadeiros Positivos)")
    axes[0].legend(frameon=False, fontsize=8.0)
    limpar_eixo_grafico(axes[0])
    
    # (B) Curvas de Desempenho Operacional ao longo dos Limiares (F2, Recall, Spec, Acurácia, F1)
    x_th = df_limiares_5["Limiar_Corte_Pct"].values
    axes[1].plot(x_th, df_limiares_5["F2"], color="#d95f02", linewidth=2.4, label="F2-Score")
    axes[1].plot(x_th, df_limiares_5["Recall"], color="#2ca02c", linewidth=2.0, label="Recall")
    axes[1].plot(x_th, df_limiares_5["Especificidade"], color="#1f77b4", linestyle="--", linewidth=1.6, label="Especificidade")
    axes[1].plot(x_th, df_limiares_5["Acuracia"], color="#7570b3", linestyle="-.", linewidth=1.7, label="Acurácia Global")
    axes[1].plot(x_th, df_limiares_5["F1"], color="gray", linestyle=":", linewidth=1.2, alpha=0.75, label="F1-Score")
    
    axes[1].axvline(thresh_youden * 100.0, color="#e41a1c", linestyle="--", linewidth=1.2,
                    label=f"Youden ({thresh_youden*100:.1f}%)")
    
    axes[1].set_title("(B) Métricas por Limiar de Alerta (Invasão >= 50%)", weight="bold")
    axes[1].set_xlabel("Limiar de Corte na Predição (%)")
    axes[1].set_ylabel("Valor da Métrica")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2)
    limpar_eixo_grafico(axes[1])
    
    # (C) Matriz de Confusão no Corte Ótimo de Youden
    cm_yd = confusion_matrix(y_bin50, yp_yd)
    sns.heatmap(
        cm_yd, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=axes[2],
        xticklabels=[f"Sem Alerta (<{thresh_youden*100:.1f}%)", f"Alerta Invasão (>{thresh_youden*100:.1f}%)"],
        yticklabels=["Real < 50%", "Real >= 50% (Invasão)"],
        annot_kws={"size": 12, "weight": "bold"}
    )
    axes[2].set_title(
        f"(C) Matriz de Confusão — Corte Youden ({thresh_youden*100:.1f}%)\n"
        f"Recall={rec_yd:.2f} | Spec={spec_yd:.2f} | F2={f2_yd:.2f} | Acc={acc_yd:.2f}",
        weight="bold"
    )
    axes[2].set_xlabel("Predição do Modelo")
    axes[2].set_ylabel("Condição Real em Campo")
    
    fig.savefig(fig_dir / "roc_auc_e_metricas_decisao.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # RMSE e MAE por Rodada/Grupo do Cross-Validation
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    x_pos = np.arange(len(df_folds))
    larg = 0.36
    
    b1 = ax.bar(x_pos - larg/2, df_folds["RMSE_Grupo"] * 100, width=larg, color="#2b5c8f", label="RMSE do Grupo")
    b2 = ax.bar(x_pos + larg/2, df_folds["MAE_Grupo"] * 100, width=larg, color="#66a61e", label="MAE do Grupo")
    
    ax.axhline(rmse_glob * 100, color="#2b5c8f", linestyle="--", linewidth=1.2, label=f"RMSE Global ({rmse_glob*100:.1f}%)")
    ax.axhline(mae_glob * 100, color="#66a61e", linestyle=":", linewidth=1.2, label=f"MAE Global ({mae_glob*100:.1f}%)")
    
    labels_x = [f"{r['Grupo_Teste']}\n(n={int(r['N_Parcelas_Teste'])})" for _, r in df_folds.iterrows()]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Erro de Predição (%)")
    ax.set_title(f"Dificuldade de Validação por Grupo Cross-Validation — {nome_esquema}", weight="bold", pad=12)
    ax.set_ylim(0, max(df_folds["RMSE_Grupo"].max() * 125, 25))
    
    for bar in b1:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h), ha="center", va="bottom", fontsize=8, weight="bold")
    for bar in b2:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width()/2, h), ha="center", va="bottom", fontsize=8)
        
    ax.legend(frameon=False, loc="upper right", ncol=2)
    limpar_eixo_grafico(ax)
    fig.savefig(fig_dir / "rmse_mae_por_fold.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Acurácia e Faixa Ótima por Faixa de Invasão (10% e 20%)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=300)
    
    df_f10_val = df_faixas_10[df_faixas_10["N_Parcelas"] > 0].copy()
    x10 = np.arange(len(df_f10_val))
    bars10 = axes[0].bar(x10, df_f10_val["MAE_Pct"], width=0.55, color="#2b5c8f", alpha=0.85, label="MAE")
    axes[0].plot(x10, df_f10_val["RMSE_Pct"], color="#d95f02", marker="o", linewidth=1.8, label="RMSE")
    
    axes[0].set_xticks(x10)
    axes[0].set_xticklabels([f"{r['Faixa_Invasao']}\n(n={int(r['N_Parcelas'])})" for _, r in df_f10_val.iterrows()], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Erro de Predição (%)")
    axes[0].set_title("(A) Desempenho por Faixa de 10% de Invasão", weight="bold")
    axes[0].set_ylim(0, max(df_f10_val["RMSE_Pct"].max() * 1.25, 30))
    for b in bars10:
        h = b.get_height()
        axes[0].annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2, h), ha="center", va="bottom", fontsize=7.5, weight="bold")
    axes[0].legend(frameon=False, fontsize=8.5)
    limpar_eixo_grafico(axes[0])
    
    df_f20_val = df_faixas_20[df_faixas_20["N_Parcelas"] > 0].copy()
    x20 = np.arange(len(df_f20_val))
    w20 = 0.35
    b20_mae = axes[1].bar(x20 - w20/2, df_f20_val["MAE_Pct"], width=w20, color="#2ca02c", alpha=0.85, label="MAE")
    b20_bias = axes[1].bar(x20 + w20/2, df_f20_val["Bias_MBE_Pct"], width=w20, color="#7570b3", alpha=0.85, label="Viés Médio (Pred - Real)")
    axes[1].axhline(0, color="black", linewidth=1.0)
 
    axes[1].set_xticks(x20)
    axes[1].set_xticklabels([f"{r['Faixa_Invasao']}\n(n={int(r['N_Parcelas'])})" for _, r in df_f20_val.iterrows()], fontsize=8.5)
    axes[1].set_ylabel("Erro / Viés de Predição (%)")
    axes[1].set_title("(B) Faixa de Funcionamento (Categorias de 20%)", weight="bold")
    for b in b20_mae:
        h = b.get_height()
        axes[1].annotate(f"{h:.1f}%", (b.get_x() + b.get_width()/2, h), ha="center", va="bottom", fontsize=8, weight="bold")
    for b in b20_bias:
        h = b.get_height()
        va_pos = "bottom" if h >= 0 else "top"
        axes[1].annotate(f"{h:+.1f}%", (b.get_x() + b.get_width()/2, h), ha="center", va=va_pos, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8.5)
    limpar_eixo_grafico(axes[1])
    
    fig.suptitle(f"Desempenho por Faixa de Porcentagem de Invasão — {nome_esquema}", weight="bold", y=1.03)
    fig.savefig(fig_dir / "desempenho_por_faixa_invasao.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Forest Plot dos Intervalos de Confiança Bootstrap 95%
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), dpi=300)
    
    # Painel Esquerdo (A): Métricas de Ajuste e Classificação (Maior = Melhor)
    metricas_score = [
        "R2_CV", "Lins_CCC"
        # "ROC_AUC_50pct",
        # "F2_CorteYouden", "Recall_CorteYouden", "Especificidade_CorteYouden", "Acuracia_CorteYouden",
        # "F2_Corte50", "Recall_Corte50", "Especificidade_Corte50"
    ]
    labels_score = [
        "R² (CV)", "Lin's CCC"
        # "ROC-AUC (>= 50%)",
        # "F2-Score (Youden)", "Recall (Youden)", "Especificidade (Youden)", "Acurácia (Youden)",
        # "F2-Score (Corte 50%)", "Recall (Corte 50%)", "Especificidade (Corte 50%)"
    ]
    df_sc = df_boot.set_index("Metrica").loc[metricas_score].reset_index()
    y_sc = np.arange(len(df_sc))
    off = 0.1
    
    axes[0].errorbar(
        df_sc["Valor_Observado_OOF"], y_sc - off,
        xerr=[df_sc["Valor_Observado_OOF"] - df_sc["IC95_Parcela_Inf"], df_sc["IC95_Parcela_Sup"] - df_sc["Valor_Observado_OOF"]],
        fmt="o", color="#2b5c8f", ecolor="#2b5c8f", elinewidth=2.2, capsize=4.0, markersize=6.5,
        label="Bootstrap por Parcela (IC 95%)"
    )
    axes[0].errorbar(
        df_sc["Valor_Observado_OOF"], y_sc + off,
        xerr=[df_sc["Valor_Observado_OOF"] - df_sc["IC95_Grupo_Inf"], df_sc["IC95_Grupo_Sup"] - df_sc["Valor_Observado_OOF"]],
        fmt="s", color="#d95f02", ecolor="#d95f02", elinewidth=2.0, capsize=4.0, markersize=6.0, alpha=0.88,
        label="Bootstrap por Grupo (IC 95%)"
    )
    for idx_r, r_b in df_sc.iterrows():
        axes[0].text(
            r_b["Valor_Observado_OOF"], idx_r - 0.25,
            f"Parcela: {r_b['Valor_Observado_OOF']:.3f} [{r_b['IC95_Parcela_Inf']:.3f}, {r_b['IC95_Parcela_Sup']:.3f}]",
            va="bottom", ha="center", fontsize=7.5, color="#2b5c8f", weight="bold"
        )
        axes[0].text(
            r_b["Valor_Observado_OOF"], idx_r + 0.26,
            f"Grupo: {r_b['Valor_Observado_OOF']:.3f} [{r_b['IC95_Grupo_Inf']:.3f}, {r_b['IC95_Grupo_Sup']:.3f}]",
            va="top", ha="center", fontsize=7.5, color="#d95f02"
        )
    axes[0].set_yticks(y_sc)
    axes[0].set_yticklabels(labels_score, fontsize=9.0)
    axes[0].invert_yaxis()
    axes[0].set_ylim(1.6, -0.6)
    axes[0].set_xlim(0.4, 1.0)
    axes[0].set_xlabel("Valor da Métrica e IC 95%")
    axes[0].set_title("(A) Métricas de Desempenho e Decisão", weight="bold", pad=10)
    limpar_eixo_grafico(axes[0])
    
    # Painel Direito (B): Métricas de Erro Contínuo (Menor = Melhor)
    metricas_erro = ["RMSE", "MAE"]
    labels_erro = ["RMSE\n(Erro Quadrático)", "MAE\n(Erro Absoluto)"]
    df_er = df_boot.set_index("Metrica").loc[metricas_erro].reset_index()
    y_er = np.arange(len(df_er))
    off_er = 0.1
    
    axes[1].errorbar(
        df_er["Valor_Observado_OOF"] * 100.0, y_er - off_er,
        xerr=[
            (df_er["Valor_Observado_OOF"] - df_er["IC95_Parcela_Inf"]) * 100.0,
            (df_er["IC95_Parcela_Sup"] - df_er["Valor_Observado_OOF"]) * 100.0
        ],
        fmt="o", color="#2b5c8f", ecolor="#2b5c8f", elinewidth=2.2, capsize=4.0, markersize=6.5,
        label="Bootstrap por Parcela (IC 95%)"
    )
    axes[1].errorbar(
        df_er["Valor_Observado_OOF"] * 100.0, y_er + off_er,
        xerr=[
            (df_er["Valor_Observado_OOF"] - df_er["IC95_Grupo_Inf"]) * 100.0,
            (df_er["IC95_Grupo_Sup"] - df_er["Valor_Observado_OOF"]) * 100.0
        ],
        fmt="s", color="#d95f02", ecolor="#d95f02", elinewidth=2.0, capsize=4.0, markersize=6.0, alpha=0.88,
        label="Bootstrap por Grupo (IC 95%)"
    )
    for idx_e, r_e in df_er.iterrows():
        axes[1].text(
            r_e["Valor_Observado_OOF"] * 100.0, idx_e - 0.25,
            f"Parcela: {r_e['Valor_Observado_OOF']*100:.1f}% [{r_e['IC95_Parcela_Inf']*100:.1f}%, {r_e['IC95_Parcela_Sup']*100:.1f}%]",
            va="bottom", ha="center", fontsize=7.8, color="#2b5c8f", weight="bold"
        )
        axes[1].text(
            r_e["Valor_Observado_OOF"] * 100.0, idx_e + 0.26,
            f"Grupo: {r_e['Valor_Observado_OOF']*100:.1f}% [{r_e['IC95_Grupo_Inf']*100:.1f}%, {r_e['IC95_Grupo_Sup']*100:.1f}%]",
            va="top", ha="center", fontsize=7.8, color="#d95f02"
        )
    axes[1].set_yticks(y_er)
    axes[1].set_yticklabels(labels_erro, fontsize=9.0)
    axes[1].invert_yaxis()
    axes[1].set_ylim(1.6, -0.6)
    axes[1].set_xlim(5.0, 25.0)
    axes[1].set_xlabel("Erro de Predição (%) e IC 95%")
    axes[1].set_title("(B) Métricas de Erro Contínuo", weight="bold", pad=10)
    limpar_eixo_grafico(axes[1])
    
    fig.suptitle(f"Forest Plot — Intervalos de Confiança Bootstrap 95% (B = {N_BOOTSTRAP}) — {nome_esquema}",
                 weight="bold", y=1.02)
    fig.savefig(fig_dir / "forest_plot_intervalos_confianca.png", bbox_inches="tight")
    plt.close(fig)
    
    logging.info("  [%s Concluído] R²=%.4f | RMSE=%.4f | AUC(50%%)=%.4f | Youden=%.1f%% | F2(Youden)=%.4f",
                 nome_esquema, r2_glob, rmse_glob, auc_50, thresh_youden*100, f2_yd)
    return dict_globais, df_folds, df_faixas_10, df_faixas_20, df_boot, risco_sub


# =============================================================================
# 5. FLUXO PRINCIPAL E SALVAMENTO DO MODELO
# =============================================================================
def main():
    setup_environment()
    df_valid = carregar_dados_validos()
    
    X_full = df_valid[PREDITORES_MODELO].values
    y_full = df_valid["p_gord"].values
    
    modelo_final = RandomForestRegressor(**HIPERPARAMETROS_RF)
    modelo_final.fit(X_full, y_full)
    
    perm = permutation_importance(modelo_final, X_full, y_full, n_repeats=40, random_state=42, n_jobs=1)
    df_importance = pd.DataFrame({
        "Feature": PREDITORES_MODELO,
        "Perm_Drop_R2_Mean": np.round(perm.importances_mean, 4),
        "Perm_Drop_R2_Std": np.round(perm.importances_std, 4),
        "MDI_Importance": np.round(modelo_final.feature_importances_, 4),
        "Pearson_r": [round(float(df_valid[f].corr(df_valid["p_gord"])), 4) for f in PREDITORES_MODELO]
    }).sort_values("Perm_Drop_R2_Mean", ascending=False).reset_index(drop=True)
    df_importance.to_csv(OUTPUT_DIR / "feature_importance_modelo_campeao.csv", index=False, encoding="utf-8")
    
    caminho_joblib = OUTPUT_DIR / "modelos_salvos" / f"{NOME_MODELO}.joblib"
    joblib.dump({
        "modelo": modelo_final,
        "nome_modelo": NOME_MODELO,
        "preditores": PREDITORES_MODELO,
        "hiperparametros": HIPERPARAMETROS_RF,
        "n_parcelas_treino": len(df_valid)
    }, caminho_joblib)
    logging.info("Modelo campeão serializado salvo em: %s", caminho_joblib)
    
    glob_voo, folds_voo, fx10_voo, fx20_voo, boot_voo, risco_voo = executar_esquema_validacao(
        df_valid, "VooFold", "voo", modelo_final, df_importance
    )
    glob_blk, folds_blk, fx10_blk, fx20_blk, boot_blk, risco_blk = executar_esquema_validacao(
        df_valid, "SpatialBlock", "bloco_espacial", modelo_final, df_importance
    )
    
    df_comp_global = pd.DataFrame([glob_voo, glob_blk])
    df_comp_global.to_csv(OUTPUT_DIR / "resumo_comparativo_voofold_vs_spatialblock.csv", index=False, encoding="utf-8")
    
    info_execucao = {
        "nome_modelo": NOME_MODELO,
        "data_execucao": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "preditores_ordenados": PREDITORES_MODELO,
        "hiperparametros": HIPERPARAMETROS_RF,
        "metricas_VooFold": glob_voo,
        "metricas_SpatialBlock": glob_blk,
        "risco_subestimacao_VooFold": risco_voo,
        "risco_subestimacao_SpatialBlock": risco_blk,
        "bootstrap_IC95_VooFold": boot_voo.to_dict(orient="records"),
        "bootstrap_IC95_SpatialBlock": boot_blk.to_dict(orient="records")
    }
    with open(OUTPUT_DIR / "metadados_execucao_modelo.json", "w", encoding="utf-8") as fj:
        json.dump(info_execucao, fj, indent=2, ensure_ascii=False)
        
    md_path = OUTPUT_DIR / "relatorio_modelo_campeao.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Relatório de Avaliação do Modelo Campeão ({NOME_MODELO})\n\n")
        f.write(f"- **Preditores ({len(PREDITORES_MODELO)}):** `{PREDITORES_MODELO}`\n")
        f.write(f"- **Hiperparâmetros:** `{HIPERPARAMETROS_RF}`\n\n")
        f.write("## 1. Desempenho Global (VooFold vs. SpatialBlock)\n\n")
        f.write(df_comp_global.to_markdown(index=False))
        f.write("\n\n## 2. Intervalos de Confiança Bootstrap 95% (VooFold)\n\n")
        f.write("> *Nota: Os ICs abaixo refletem a variabilidade amostral das 47 parcelas e dos 6 voos avaliados dentro do domínio amostrado; o desempenho em áreas geograficamente independentes pode apresentar variabilidade superior.*\n\n")
        f.write(boot_voo.to_markdown(index=False))
        f.write("\n\n## 3. Intervalos de Confiança Bootstrap 95% (SpatialBlock)\n\n")
        f.write(boot_blk.to_markdown(index=False))
        f.write("\n\n## 4. Auditoria de Risco Assimétrico (Subestimação vs. Superestimação)\n\n")
        f.write(pd.DataFrame([{"Esquema": "VooFold", **risco_voo}, {"Esquema": "SpatialBlock", **risco_blk}]).to_markdown(index=False))
        f.write("\n\n## 5. Acurácia por Faixa de 20% de Invasão (VooFold)\n\n")
        f.write(fx20_voo.to_markdown(index=False))
        f.write("\n")
        
    logging.info("Relatório completo salvo em: %s", md_path)


if __name__ == "__main__":
    main()