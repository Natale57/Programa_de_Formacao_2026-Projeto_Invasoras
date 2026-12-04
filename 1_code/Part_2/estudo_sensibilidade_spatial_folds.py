"""
===============================================================================
ESTUDO DE SENSIBILIDADE: VALIDAÇÃO ESPACIAL (SPATIALFOLD LIVRE VS. BALANCEADO)
===============================================================================

Objetivo:
  Investigar como o número de blocos espaciais (K) e o balanceamento forçado
  do tamanho dos folds (ex.: ~15% a 20% das parcelas por teste) influenciam:
    1. Erros de predição (RMSE Global OOF, RMSE Média dos Folds, MAE, R², CCC);
    2. Viés (Bias MBE) e Gap de Overfitting (R² Treino - R² CV);
    3. Autocorrelação espacial dos resíduos (Moran's I e p-valor);
    4. Separação geográfica efetiva entre treino e teste (trade-off de vazamento espacial).
"""

import os
import sys
import re
import json
import struct
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import pyproj
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error
)

warnings.filterwarnings("ignore")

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
# 1. PAINEL DE CONFIGURAÇÃO DO ESTUDO
# =============================================================================

NOME_MODELO = "Campeao_5Vars"

PREDITORES_MODELO = sorted([
    "rgri_rcvq",
    "exg_p10",
    "ari2_p90",
    "dem_roughness_std",
    "rgri_skew"
])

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

# Valores de K (número de grupos espaciais) para investigar
LISTA_K_GRUPOS = [3, 4, 5, 6, 7, 8]

# Modos de agrupamento espacial a comparar
MODOS_AGRUPAMENTO = ["KMeans_Livre", "KMeans_Balanceado"]

# Faixa alvo de proporção de parcelas no teste por fold
FAIXA_TESTE_MIN_PCT = 15.0
FAIXA_TESTE_MAX_PCT = 20.0

TOLERANCIA_SOMA_PARCELA = 0.015
CRS_METRICO = "EPSG:31983"
SEED_CLUSTERING = 42

# Caminhos
BASE_DIR = Path(".")
DATASET_PATH = BASE_DIR / "extracao_features_output" / "dataset_modelagem_curado.csv"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
OUTPUT_DIR = BASE_DIR / "estudo_spatial_folds_output"


# =============================================================================
# 2. CONFIGURAÇÃO DO AMBIENTE E FUNÇÕES AUXILIARES
# =============================================================================
def setup_environment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "figuras_consolidadas").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "detalhes_por_configuracao").mkdir(parents=True, exist_ok=True)

    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_estudo_spatial.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente do estudo espacial inicializado em: %s", OUTPUT_DIR.resolve())


def limpar_eixo(ax, remover_todos_eixos=False):
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if remover_todos_eixos:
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
            "x_utm": round(float(x_u), 3),
            "y_utm": round(float(y_u), 3)
        })
    return pd.DataFrame(regs).sort_values("id_parcela").reset_index(drop=True)


def carregar_dados_validos():
    cands = [
        DATASET_PATH,
        BASE_DIR / "dataset_modelagem_curado.csv",
        BASE_DIR / "extracao_features_output" / "dataset_modelagem_curado_v2.csv"
    ]
    caminho = next((p for p in cands if p.exists()), None)
    if caminho is None:
        logging.error("Arquivo dataset_modelagem_curado.csv não encontrado!")
        sys.exit(1)

    df = pd.read_csv(caminho)
    cols_prop = ["p_gord", "p_nat", "p_solo", "p_outros"]
    df["soma_proporcoes"] = df[cols_prop].sum(axis=1)
    df_valid = df[(df["soma_proporcoes"] - 1.0).abs() <= TOLERANCIA_SOMA_PARCELA].copy().reset_index(drop=True)

    df_coords = extrair_coordenadas_reais_shp_puro(SHP_PATH)
    if df_coords is not None:
        df_valid = df_valid.merge(df_coords, on="id_parcela", how="left")
    elif "x_utm" not in df_valid.columns:
        logging.error("Coordenadas UTM não encontradas (nem no shapefile nem no CSV).")
        sys.exit(1)

    logging.info("Parcelas válidas carregadas: %d", len(df_valid))
    return df_valid


# =============================================================================
# 3. ALGORITMOS DE AGRUPAMENTO ESPACIAL (LIVRE VS. BALANCEADO)
# =============================================================================
def agrupar_kmeans_livre(coords_xy, k, seed=42):
    """K-Means geográfico padrão (sem restrição de tamanho por bloco)."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=30)
    labels = km.fit_predict(coords_xy)
    return _ordenar_labels_por_eixo_espacial(coords_xy, labels)


def agrupar_kmeans_balanceado(coords_xy, k, seed=42, n_init=25, max_iter=100):
    """
    K-Means Espacial Balanceado (Constrained K-Means):
    Garante que todos os K blocos tenham tamanho igual a floor(N/K) ou ceil(N/K), minimizando a soma das distâncias quadráticas intra-bloco.
    """
    n = len(coords_xy)
    base_size = n // k
    resto = n % k
    tamanhos_alvo = [base_size + 1] * resto + [base_size] * (k - resto)

    slot_to_cluster = np.concatenate([np.full(sz, cid, dtype=int) for cid, sz in enumerate(tamanhos_alvo)])

    rng = np.random.default_rng(seed)
    melhor_inercia = np.inf
    melhores_labels = None

    for init_i in range(n_init):
        if init_i == 0:
            # Primeira inicialização parte dos centroides do K-Means padrão
            km_init = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(coords_xy)
            centroides = km_init.cluster_centers_.copy()
        else:
            idx_init = rng.choice(n, size=k, replace=False)
            centroides = coords_xy[idx_init].copy()

        labels_prev = None
        for _ in range(max_iter):
            # Matriz de custo N x N (distância quadrática de cada parcela a cada slot)
            slot_centers = centroides[slot_to_cluster]
            cost_matrix = cdist(coords_xy, slot_centers, metric="sqeuclidean")

            _, col_ind = linear_sum_assignment(cost_matrix)
            labels = slot_to_cluster[col_ind]

            # Atualiza centroides
            novos_centroides = np.array([coords_xy[labels == c].mean(axis=0) for c in range(k)])
            if labels_prev is not None and np.array_equal(labels, labels_prev):
                break
            labels_prev = labels.copy()
            centroides = novos_centroides

        inercia = float(np.sum((coords_xy - centroides[labels]) ** 2))
        if inercia < melhor_inercia:
            melhor_inercia = inercia
            melhores_labels = labels.copy()

    return _ordenar_labels_por_eixo_espacial(coords_xy, melhores_labels)


def _ordenar_labels_por_eixo_espacial(coords_xy, labels):
    """Numera os blocos de 1 a K ordenados de Sul-Oeste para Norte-Leste para consistência visual."""
    k = len(np.unique(labels))
    centros = [coords_xy[labels == c].mean(axis=0) for c in range(k)]
    ordem = np.argsort([c[0] + c[1] for c in centros])
    mapa = {old_c: f"Bloco {new_i + 1}" for new_i, old_c in enumerate(ordem)}
    return np.array([mapa[c] for c in labels])


# =============================================================================
# 4. MÉTRICAS ESTATÍSTICAS E DIAGNÓSTICO ESPACIAL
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
        idx_near = np.argsort(dist_mat[i])[1:k_vizinhos + 1]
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


def avaliar_configuracao_espacial(df_valid, k, modo, modelo_base):
    """Executa SpatialBlock CV para um par (K, modo), calcula métricas e distância treino-teste."""
    X = df_valid[PREDITORES_MODELO].values
    y = df_valid["p_gord"].values
    coords_xy = df_valid[["x_utm", "y_utm"]].values

    if modo == "KMeans_Livre":
        grupos = agrupar_kmeans_livre(coords_xy, k, seed=SEED_CLUSTERING)
    else:
        grupos = agrupar_kmeans_balanceado(coords_xy, k, seed=SEED_CLUSTERING)

    gkf = GroupKFold(n_splits=k)
    preds_oof = np.zeros_like(y)
    r2_tr_list = []
    dists_nn_m = np.zeros_like(y)
    folds_info = []

    for fold_idx, (tr, te) in enumerate(gkf.split(X, y, groups=grupos), start=1):
        nome_bloco = str(grupos[te][0])
        rf = clone(modelo_base)
        rf.fit(X[tr], y[tr])

        p_te = np.clip(rf.predict(X[te]), 0.0, 1.0)
        p_tr = np.clip(rf.predict(X[tr]), 0.0, 1.0)
        preds_oof[te] = p_te

        # Distância euclidiana (m) de cada parcela de teste à parcela de treino mais próxima
        d_mat_te_tr = cdist(coords_xy[te], coords_xy[tr], metric="euclidean")
        d_min_te = np.min(d_mat_te_tr, axis=1)
        dists_nn_m[te] = d_min_te

        r2_tr = float(r2_score(y[tr], p_tr))
        r2_tr_list.append(r2_tr)

        folds_info.append({
            "Fold": fold_idx,
            "Bloco": nome_bloco,
            "N_Teste": int(len(te)),
            "Pct_Teste": round(100.0 * len(te) / len(y), 1),
            "RMSE_Fold": round(float(root_mean_squared_error(y[te], p_te)), 4),
            "MAE_Fold": round(float(mean_absolute_error(y[te], p_te)), 4),
            "Bias_MBE_Fold": round(float(np.mean(p_te - y[te])), 4),
            "Dist_Min_Treino_m": round(float(np.min(d_min_te)), 1),
            "Dist_Mediana_Treino_m": round(float(np.median(d_min_te)), 1)
        })

    df_folds = pd.DataFrame(folds_info).sort_values("Bloco").reset_index(drop=True)

    # Salva detalhamento por configuração
    tag = f"{modo}_K{k}"
    sub_dir = OUTPUT_DIR / "detalhes_por_configuracao" / tag
    sub_dir.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(sub_dir / "metricas_por_fold.csv", index=False, encoding="utf-8")

    df_pred_out = df_valid[["id_parcela", "voo", "x_utm", "y_utm", "p_gord"]].copy()
    df_pred_out["bloco_espacial"] = grupos
    df_pred_out["p_gord_predito"] = np.round(preds_oof, 4)
    df_pred_out["residuo"] = np.round(y - preds_oof, 4)
    df_pred_out["dist_vizinho_treino_m"] = np.round(dists_nn_m, 1)
    df_pred_out.to_csv(sub_dir / "predicoes_parcelas.csv", index=False, encoding="utf-8")

    # Métricas Globais e entre folds
    rmse_oof = float(root_mean_squared_error(y, preds_oof))
    mae_oof = float(mean_absolute_error(y, preds_oof))
    r2_oof = float(r2_score(y, preds_oof))
    ccc_oof = calcular_lins_ccc(y, preds_oof)
    mbe_oof = float(np.mean(preds_oof - y))
    moran_i, moran_p = calcular_morans_i_residuos(y - preds_oof, coords_xy)
    gap_r2 = float(np.mean(r2_tr_list) - r2_oof)

    tamanhos = sorted(df_folds["N_Teste"].tolist(), reverse=True)
    min_pct = float(df_folds["Pct_Teste"].min())
    max_pct = float(df_folds["Pct_Teste"].max())
    dentro_alvo = (min_pct >= (FAIXA_TESTE_MIN_PCT - 0.5)) and (max_pct <= (FAIXA_TESTE_MAX_PCT + 1.5)) # tolerância de 0.5% para min e 1.5% para max

    resumo = {
        "Modo": modo,
        "K_Grupos": k,
        "Tamanhos_Folds": str(tamanhos),
        "Min_Pct_Teste": min_pct,
        "Max_Pct_Teste": max_pct,
        "Faixa_15_20pct": "SIM" if dentro_alvo else "NAO",
        "RMSE_Global_OOF": round(rmse_oof, 4),
        "RMSE_Media_Folds": round(float(df_folds["RMSE_Fold"].mean()), 4),
        "RMSE_DP_Folds": round(float(df_folds["RMSE_Fold"].std(ddof=1)), 4),
        "MAE_Global_OOF": round(mae_oof, 4),
        "R2_CV": round(r2_oof, 4),
        "Lins_CCC": round(ccc_oof, 4),
        "Bias_MBE": round(mbe_oof, 4),
        "Gap_Overfit_R2": round(gap_r2, 4),
        "Morans_I_Residuos": moran_i,
        "Morans_p_valor": moran_p,
        "Dist_Min_Treino_Teste_m": round(float(np.min(dists_nn_m)), 1),
        "Dist_Mediana_Treino_Teste_m": round(float(np.median(dists_nn_m)), 1)
    }

    logging.info(
        "[%-17s | K=%d] Tamanhos=%-22s | RMSE_OOF=%.4f | Bias=%+.4f | Moran_I=%+.4f (p=%.2f) | Dist_Med=%.0fm",
        modo, k, str(tamanhos), rmse_oof, mbe_oof, moran_i, moran_p, float(np.median(dists_nn_m))
    )
    return resumo, grupos, preds_oof


# =============================================================================
# 5. VISUALIZAÇÕES DO ESTUDO DE SENSIBILIDADE
# =============================================================================
def gerar_figuras_consolidadas(df_resumo, df_valid, mapa_grupos):
    fig_dir = OUTPUT_DIR / "figuras_consolidadas"
    cores_modo = {"KMeans_Livre": "#2b5c8f", "KMeans_Balanceado": "#d95f02"}
    marcadores = {"KMeans_Livre": "o", "KMeans_Balanceado": "s"}

    # -------------------------------------------------------------------------
    # Figura 1: Sensibilidade de Erros, Viés, Moran's I e Separação Espacial vs. K
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    plt.subplots_adjust(hspace=0.32, wspace=0.22)

    # (A) RMSE Global OOF e RMSE Média dos Folds
    for modo in MODOS_AGRUPAMENTO:
        sub = df_resumo[df_resumo["Modo"] == modo].sort_values("K_Grupos")
        axes[0, 0].plot(sub["K_Grupos"], sub["RMSE_Global_OOF"] * 100,
                        color=cores_modo[modo], marker=marcadores[modo], linewidth=2.1,
                        label=f"{modo} (RMSE OOF)")
        axes[0, 0].plot(sub["K_Grupos"], sub["RMSE_Media_Folds"] * 100,
                        color=cores_modo[modo], linestyle="--", alpha=0.65, linewidth=1.4,
                        label=f"{modo} (Média Folds)")
    axes[0, 0].axvspan(5.5, 6.5, color="#e5f5e0", alpha=0.6, label="~15%–20% Teste (K=6)")
    axes[0, 0].set_title("(A) Sensibilidade do RMSE ao Número de Blocos (K)", weight="bold")
    axes[0, 0].set_xlabel("Número de Blocos Espaciais (K)")
    axes[0, 0].set_ylabel("RMSE (%)")
    axes[0, 0].set_xticks(LISTA_K_GRUPOS)
    axes[0, 0].legend(frameon=False, fontsize=7.8, loc="best")
    limpar_eixo(axes[0, 0])

    # (B) Viés Médio (Bias MBE %) e Gap de Overfitting
    for modo in MODOS_AGRUPAMENTO:
        sub = df_resumo[df_resumo["Modo"] == modo].sort_values("K_Grupos")
        axes[0, 1].plot(sub["K_Grupos"], sub["Bias_MBE"] * 100,
                        color=cores_modo[modo], marker=marcadores[modo], linewidth=2.1,
                        label=f"{modo} (Viés MBE %)")
    axes[0, 1].axhline(0, color="black", linestyle="--", linewidth=1.0)
    axes[0, 1].axvspan(5.5, 6.5, color="#e5f5e0", alpha=0.6)
    axes[0, 1].set_title("(B) Viés Médio (Predito - Observado) vs. K", weight="bold")
    axes[0, 1].set_xlabel("Número de Blocos Espaciais (K)")
    axes[0, 1].set_ylabel("Viés Médio MBE (%)")
    axes[0, 1].set_xticks(LISTA_K_GRUPOS)
    axes[0, 1].legend(frameon=False, fontsize=8.2, loc="best")
    limpar_eixo(axes[0, 1])

    # (C) Autocorrelação Espacial dos Resíduos (Moran's I)
    for modo in MODOS_AGRUPAMENTO:
        sub = df_resumo[df_resumo["Modo"] == modo].sort_values("K_Grupos")
        axes[1, 0].plot(sub["K_Grupos"], sub["Morans_I_Residuos"],
                        color=cores_modo[modo], marker=marcadores[modo], linewidth=2.1,
                        label=f"{modo}")
        # for _, r in sub.iterrows():
        #     axes[1, 0].annotate(f"p={r['Morans_p_valor']:.2f}",
        #                         (r["K_Grupos"], r["Morans_I_Residuos"]),
        #                         textcoords="offset points", xytext=(0, 7 if modo == "KMeans_Livre" else -12),
        #                         ha="center", fontsize=7.2, color=cores_modo[modo])
    axes[1, 0].axhline(0, color="black", linestyle="--", linewidth=1.0, label="Sem autocorrelação (0)")
    axes[1, 0].axvspan(5.5, 6.5, color="#e5f5e0", alpha=0.6)
    axes[1, 0].set_title("(C) Autocorrelação Espacial dos Resíduos (Moran's I)", weight="bold")
    axes[1, 0].set_xlabel("Número de Blocos Espaciais (K)")
    axes[1, 0].set_ylabel("Índice Global de Moran (I)")
    axes[1, 0].set_xticks(LISTA_K_GRUPOS)
    axes[1, 0].legend(frameon=False, fontsize=8.2, loc="best")
    limpar_eixo(axes[1, 0])

    # (D) Trade-off de Separação Espacial (Distância Mediana Treino–Teste)
    for modo in MODOS_AGRUPAMENTO:
        sub = df_resumo[df_resumo["Modo"] == modo].sort_values("K_Grupos")
        axes[1, 1].plot(sub["K_Grupos"], sub["Dist_Mediana_Treino_Teste_m"],
                        color=cores_modo[modo], marker=marcadores[modo], linewidth=2.1,
                        label=f"{modo} (Mediana)")
        axes[1, 1].plot(sub["K_Grupos"], sub["Dist_Min_Treino_Teste_m"],
                        color=cores_modo[modo], linestyle=":", alpha=0.75, linewidth=1.4,
                        label=f"{modo} (Mínima)")
    axes[1, 1].axvspan(5.5, 6.5, color="#e5f5e0", alpha=0.6)
    axes[1, 1].set_title("(D) Separação Espacial Efetiva Treino–Teste (m)", weight="bold")
    axes[1, 1].set_xlabel("Número de Blocos Espaciais (K)")
    axes[1, 1].set_ylabel("Distância ao Vizinho de Treino (m)")
    axes[1, 1].set_xticks(LISTA_K_GRUPOS)
    axes[1, 1].legend(frameon=False, fontsize=7.8, loc="best")
    limpar_eixo(axes[1, 1])

    fig.suptitle(f"Estudo de Sensibilidade: Número de Blocos Espaciais e Balanceamento — {NOME_MODELO}",
                 weight="bold", y=0.98)
    fig.savefig(fig_dir / "sensibilidade_k_erros_vies_moran.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figura 2: Comparação Visual das Partições Espaciais (K = 4, 5, 6)
    # -------------------------------------------------------------------------
    k_vis = [k for k in [4, 5, 6] if k in LISTA_K_GRUPOS]
    if k_vis:
        fig2, axes2 = plt.subplots(len(MODOS_AGRUPAMENTO), len(k_vis),
                                   figsize=(5.2 * len(k_vis), 4.8 * len(MODOS_AGRUPAMENTO)), dpi=300)
        if len(k_vis) == 1:
            axes2 = np.array(axes2).reshape(len(MODOS_AGRUPAMENTO), 1)

        for r_i, modo in enumerate(MODOS_AGRUPAMENTO):
            for c_i, k in enumerate(k_vis):
                ax = axes2[r_i, c_i]
                grp = mapa_grupos[(modo, k)]
                df_tmp = df_valid[["x_utm", "y_utm", "voo"]].copy()
                df_tmp["Bloco"] = grp
                sns.scatterplot(
                    data=df_tmp, x="x_utm", y="y_utm", hue="Bloco", style="voo",
                    palette="tab10", s=85, ax=ax
                )
                tams = sorted(pd.Series(grp).value_counts().tolist(), reverse=True)
                ax.set_title(f"{modo} — K={k}\nTamanhos: {tams}", weight="bold", pad=8)
                ax.legend(frameon=False, fontsize=7.0, loc="upper center",
                          bbox_to_anchor=(0.5, -0.02), ncol=3)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel("")
                ax.set_ylabel("")

        fig2.suptitle("Partições Espaciais: K-Means Livre vs. Balanceado (Formato = Voo)",
                      weight="bold", y=1.01)
        plt.tight_layout()
        fig2.savefig(fig_dir / "mapa_comparativo_particoes_espaciais.png", bbox_inches="tight")
        plt.close(fig2)


def gerar_grafico_e_tabela_variabilidade_rmse(df_resumo, output_dir=OUTPUT_DIR):
    """Gera a tabela consolidada (CSV e Markdown) e um pointplot mostrando a variabilidade do RMSE entre folds para cada configuração (K e modo de agrupamento).
    """
    from matplotlib.lines import Line2D

    output_dir = Path(output_dir)
    fig_dir = output_dir / "figuras_consolidadas"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consolida Mín, Máx, Amplitude e CV (%) a partir dos CSVs de cada fold
    linhas_var = []
    for _, row in df_resumo.iterrows():
        modo = row["Modo"]
        k = int(row["K_Grupos"])
        fold_csv = output_dir / "detalhes_por_configuracao" / f"{modo}_K{k}" / "metricas_por_fold.csv"

        if fold_csv.exists():
            df_f = pd.read_csv(fold_csv)
            rmse_min = float(df_f["RMSE_Fold"].min())
            rmse_max = float(df_f["RMSE_Fold"].max())
        else:
            rmse_min = np.nan
            rmse_max = np.nan

        rmse_oof = float(row["RMSE_Global_OOF"])
        rmse_med = float(row["RMSE_Media_Folds"])
        rmse_dp = float(row["RMSE_DP_Folds"])
        cv_pct = (rmse_dp / rmse_med) * 100.0 if rmse_med > 0 else np.nan
        amp_pct = (rmse_max - rmse_min) * 100.0 if not np.isnan(rmse_min) else np.nan

        linhas_var.append({
            "Modo": modo,
            "K_Grupos": k,
            "Tamanhos_Folds": row["Tamanhos_Folds"],
            "RMSE_Global_OOF_Pct": round(rmse_oof * 100.0, 2),
            "RMSE_Media_Folds_Pct": round(rmse_med * 100.0, 2),
            "RMSE_DP_Folds_Pct": round(rmse_dp * 100.0, 2),
            "RMSE_Min_Fold_Pct": round(rmse_min * 100.0, 2) if not np.isnan(rmse_min) else np.nan,
            "RMSE_Max_Fold_Pct": round(rmse_max * 100.0, 2) if not np.isnan(rmse_max) else np.nan,
            "Amplitude_Min_Max_pp": round(amp_pct, 2) if not np.isnan(amp_pct) else np.nan,
            "CV_Folds_Pct": round(cv_pct, 1)
        })

    df_var = pd.DataFrame(linhas_var)

    # Salva tabela em CSV e Markdown
    df_var.to_csv(output_dir / "tabela_variabilidade_rmse_folds.csv", index=False, encoding="utf-8")
    md_tab = output_dir / "tabela_variabilidade_rmse_folds.md"
    with open(md_tab, "w", encoding="utf-8") as f:
        f.write("# Variabilidade do RMSE entre Folds (K-Means Livre vs. Balanceado)\n\n")
        f.write(df_var.to_markdown(index=False))
        f.write("\n")

    # 2. Pointplot
    cores = {"KMeans_Livre": "#2b5c8f", "KMeans_Balanceado": "#d95f02"}
    titulos = {"KMeans_Livre": "(A) K-Means Livre", "KMeans_Balanceado": "(B) K-Means Balanceado"}

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=300, sharey=True, facecolor="white")
    plt.subplots_adjust(wspace=0.12)

    y_max_global = np.nanmax(df_var["RMSE_Max_Fold_Pct"].values)
    y_lim_sup = max(32.0, np.ceil((y_max_global + 3.0) / 5.0) * 5.0)

    for ax, modo in zip(axes, MODOS_AGRUPAMENTO):
        sub = df_var[df_var["Modo"] == modo].sort_values("K_Grupos")
        ks = sub["K_Grupos"].values.astype(float)
        x_f = ks
        x_oof = ks
        cor = cores[modo]

        oof = sub["RMSE_Global_OOF_Pct"].values
        med = sub["RMSE_Media_Folds_Pct"].values
        dp = sub["RMSE_DP_Folds_Pct"].values
        vmin = sub["RMSE_Min_Fold_Pct"].values
        vmax = sub["RMSE_Max_Fold_Pct"].values
        cvs = sub["CV_Folds_Pct"].values

        ax.vlines(x_f, vmin, vmax, color=cor, linewidth=1.3, alpha=0.65, zorder=2)
        ax.scatter(x_f, vmin, color=cor, marker="_", s=55, linewidths=1.4, alpha=0.8, zorder=2)
        ax.scatter(x_f, vmax, color=cor, marker="_", s=55, linewidths=1.4, alpha=0.8, zorder=2)

        # Barra mais espessa para Média ± 1 DP
        ax.vlines(
            x_f, np.maximum(0.0, med - dp), med + dp,
            color=cor, linewidth=4.8, alpha=0.85, zorder=3
        )

        # Ponto da Média dos Folds + tendência
        ax.plot(
            x_f, med,
            color=cor, linestyle="--", linewidth=1.2, alpha=0.6,
            marker="s", markerfacecolor="white", markeredgecolor=cor,
            markeredgewidth=1.8, markersize=6.2, zorder=4
        )

        # RMSE Global
        ax.plot(
            x_oof, oof,
            color="#111111", linestyle="-", linewidth=1.8,
            marker="o", markersize=5.8, zorder=5
        )

        cv_min, cv_max, cv_med = np.nanmin(cvs), np.nanmax(cvs), np.nanmean(cvs)
        ax.set_title(
            f"{titulos[modo]}\nCV entre folds: {cv_min:.1f}% a {cv_max:.1f}% (Média: {cv_med:.1f}%)",
            weight="bold", pad=10
        )

        ax.set_xticks(ks)
        ax.set_xticklabels([f"K={int(k)}\n(CV {cv:.1f}%)" for k, cv in zip(ks, cvs)], fontsize=8.5)
        ax.set_xlim(ks.min() - 0.55, ks.max() + 0.55)
        ax.set_xlabel("Número de Blocos Espaciais (K)", labelpad=8)
        ax.set_ylim(0, y_lim_sup)
        limpar_eixo(ax)

    axes[0].set_ylabel("RMSE (%)")

    # Legenda única e limpa abaixo da figura
    handles_leg = [
        Line2D([0], [0], color="#111111", marker="o", lw=1.8, ms=5.8, label="RMSE Global"),
        Line2D([0], [0], color="#555555", ls="--", lw=1.2, marker="s", mfc="white", mec="#555555", mew=1.8, ms=6.2, label="RMSE Média dos Folds"),
        Line2D([0], [0], color="#555555", lw=4.8, alpha=0.85, label="Média ± 1 DP"),
        Line2D([0], [0], color="#555555", lw=1.3, alpha=0.75, marker="|", ms=7, label="Amplitude (Mín – Máx)")
    ]
    fig.legend(
        handles=handles_leg, loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncol=4, frameon=False, fontsize=9.0
    )

    fig.suptitle(
        f"Variabilidade do RMSE entre Folds por Estratégia e Número de Blocos — {NOME_MODELO}",
        weight="bold", y=1.02
    )
    fig.savefig(fig_dir / "pointplot_variabilidade_rmse_folds.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    logging.info("Pointplot e tabela de variabilidade salvos em: %s", output_dir.resolve())
    return df_var


# =============================================================================
# 6. FLUXO PRINCIPAL
# =============================================================================
def main():
    setup_environment()
    df_valid = carregar_dados_validos()

    modelo_base = RandomForestRegressor(**HIPERPARAMETROS_RF)
    registros = []
    mapa_grupos = {}

    for modo in MODOS_AGRUPAMENTO:
        logging.info("=== Avaliando Modo: %s ===", modo)
        for k in LISTA_K_GRUPOS:
            res, grupos, _ = avaliar_configuracao_espacial(df_valid, k, modo, modelo_base)
            registros.append(res)
            mapa_grupos[(modo, k)] = grupos

    df_resumo = pd.DataFrame(registros)
    df_resumo.to_csv(OUTPUT_DIR / "resumo_sensibilidade_spatial_folds.csv", index=False, encoding="utf-8")

    gerar_figuras_consolidadas(df_resumo, df_valid, mapa_grupos)
    gerar_grafico_e_tabela_variabilidade_rmse(df_resumo, OUTPUT_DIR)

    md_path = OUTPUT_DIR / "relatorio_sensibilidade_spatial_folds.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Estudo de Sensibilidade: SpatialFold Livre vs. Balanceado ({NOME_MODELO})\n\n")
        f.write(f"- **N Parcelas Válidas:** {len(df_valid)}\n")
        f.write(f"- **Preditores:** `{PREDITORES_MODELO}`\n")
        f.write(f"- **Hiperparâmetros:** `{HIPERPARAMETROS_RF}`\n")
        f.write(f"- **Alvo de Balanceamento:** {FAIXA_TESTE_MIN_PCT:.0f}% a {FAIXA_TESTE_MAX_PCT:.0f}% por fold\n\n")
        f.write("## Tabela Comparativa Consolidada\n\n")
        f.write(df_resumo.to_markdown(index=False))
        f.write("\n")

    logging.info("Estudo finalizado! Resultados salvos em: %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()