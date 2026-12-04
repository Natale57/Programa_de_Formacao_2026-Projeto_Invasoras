import sys
import json
import time
import struct
import hashlib
import logging
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error,
    roc_auc_score,
    f1_score
)

warnings.filterwarnings("ignore")

# =============================================================================
# 1. PAINEL DE CONTROLE
# =============================================================================

# CONJUNTOS DE PREDITORES PARA TESTAR
CONJUNTOS_PREDITORES = {
    "Campeao_Baseline_5Vars": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10"
    ],
    "02_Auto_Indices_Base": [
        "ndvi", "gndvi", "exg", "ari2", "rgri", "ngrdi", "ndre", "dem_roughness"
    ],
    "03_Top10_Recomendados_Extracao_Colin90": [
        "rgri_rcvq", "ngrdi_iqr", "ngrdi_std", "rgri_cv", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10", "exg_std", "ndvi_p90"
    ],
    "04_Top10_Recomendados_Extracao_Colin80": [
        "rgri_rcvq", "ngrdi_std", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10", "gndvi_p10", "ngrdi_p10", "ndre_std", "exg_iqr"
    ],
    "05_Top10_Recomendados_Extracao_Colin70": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10", "ngrdi_p10", "ndre_std", "rgri_skew", "ndvi_mean", "ndre_skew"
    ],
    "06_Baseline_Outros_Neg_6Vars": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10", "ngrdi_p10"
    ],
    "07_Baseline_Outros_Neg_7Vars": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std", "exg_p10", "ngrdi_p10", "rgri_skew"
    ],
    "08_Baseline_4Vars": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10"
    ],
    "09_Baseline_4VarsII": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std"
    ],
    "10_Baseline_4VarsIII": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "exg_p10"
    ],
    "11_Baseline_Top_3Vars": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055"
    ],
    "12_Baseline_3Vars": [
        "rgri_rcvq", "dem_roughness_std", "exg_p10"
    ],
    "13_Baseline_3VarsII": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std"
    ],
    "14_Baseline_3VarsIII": [
        "rgri_rcvq", "ari2_p90", "exg_p10"
    ],
    "15_Baseline_5Vars": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "ngrdi_p10"
    ],
    "16_Baseline_5VarsII": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "ndre_std"
    ],
    "17_Baseline_5VarsIII": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "rgri_skew"
    ],
    "18_Baseline_5VarsIV": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "ndvi_mean"
    ],
    "19_Baseline_5VarsV": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "ndre_skew"
    ],
    "20_Baseline_Top_2Vars": [
        "rgri_rcvq", "exg_p10"
    ],
    "21_Baseline_5Vars_Colin90": [
        "rgri_rcvq", "ngrdi_iqr", "ngrdi_std", "rgri_cv", "ari2_p90"
    ],
    "22_Baseline_5Vars_Colin80": [
        "rgri_rcvq", "ngrdi_std", "ari2_p90", "frac_ndvi_ge_055", "dem_roughness_std"
    ],
    
    "23_Baseline_5Vars_Colin60": [
        "rgri_rcvq", "dem_roughness_std", "exg_p10", "ari2_p10", "ndre_std"
    ],
    "24_Baseline_4Vars_Colin60": [
        "rgri_rcvq", "dem_roughness_std", "exg_p10", "ari2_p10"
    ],
    "25_Baseline_5Vars_Colin65": [
        "rgri_rcvq", "ari2_p90", "frac_ndvi_ge_055", "dem_amplitude_p95_p05", "exg_p10"
    ],
    "26_Baseline_4Vars_Colin65": [
        "rgri_rcvq", "ari2_p90", "exg_p10", "ngrdi_p10"
    ],
    "27_Baseline_5Vars_Colin65II": [
        "rgri_rcvq", "ari2_p90", "dem_amplitude_p95_p05", "exg_p10", "rgri_skew"
    ],
    "28_Baseline_5Vars_Colin60II": [
        "rgri_rcvq", "dem_roughness_std", "exg_p10", "ari2_p10", "rgri_skew"
    ],
    "29_Baseline_4VarsIV": [
        "rgri_rcvq", "ari2_p90", "exg_p10", "rgri_skew"
    ],
    "30_Top5_Corr_Pearson": [
        "rgri_rcvq", "ngrdi_iqr", "ngrdi_std", "rgri_iqr", "rgri_cv"
    ],
    "31_Top4_Corr_Pearson": [
        "rgri_rcvq", "ngrdi_iqr", "ngrdi_std", "rgri_iqr"
    ],
    "32_Top5_Corr_Pearson_PosNeg": [
        "rgri_rcvq", "ngrdi_iqr", "ngrdi_std", "exg_p10", "ngrdi_p10"
    ],
    "33_Top4_Corr_Pearson": [
        "rgri_rcvq", "ngrdi_iqr", "exg_p10", "ngrdi_p10"
    ],
    "34_Baseline_5Vars2DEM": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "dem_amplitude_p95_p05"
    ],
    "35_Baseline_6Vars2DEM": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "rgri_skew", "dem_amplitude_p95_p05"
    ],
    "35_Baseline_6Vars2DEMII": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "frac_ndvi_ge_055", "dem_amplitude_p95_p05"
    ],
    "36_Baseline_5VarsFRAC": [
        "rgri_rcvq", "ari2_p90", "dem_roughness_std", "exg_p10", "frac_ndvi_ge_055"
    ],
    
}


# GRADE DE HIPERPARÂMETROS DO RANDOM FOREST
GRID_HIPERPARAMETROS = {
    "n_estimators": [75, 150, 200, 300],
    "max_depth": [4, 5, 6],
    "min_samples_leaf": [3, 4],
    "max_features": ["sqrt", 0.7],
    "criterion": ["absolute_error"],
    "max_samples": [None, 0.85]
}

# METAS E LIMITES
META_RMSE_ALVO = 0.150          # Alvo: RMSE < 15% (0.150)
MAX_GAP_R2_OVERFIT = 0.250      # Alerta se (R² Treino - R² CV) > 0.25
TOLERANCIA_SOMA_PARCELA = 0.015 # Filtra parcelas com soma != 1.0
RANDOM_SEED = 20261110

OUTPUT_DIR = Path("tuning_batch_output")
FIGURES_DIR = OUTPUT_DIR / "figuras"
HISTORICO_METRICAS_CSV = OUTPUT_DIR / "historico_simulacoes_metricas.csv"
HISTORICO_IMPORTANCE_CSV = OUTPUT_DIR / "historico_feature_importance.csv"
LOG_EXECUCOES_JSONL = OUTPUT_DIR / "log_detalhado_simulacoes.jsonl"


# =============================================================================
# 2. INICIALIZAÇÃO
# =============================================================================
def setup_environment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
        
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_batch_tuning.log", mode="a", encoding="utf-8")
        ]
    )


def resolver_preditores_inteligente(lista_nomes, df_valid):
    # Resolve nomes de preditores para colunas existentes no dataset
    colunas_disponiveis = set(df_valid.columns)
    resolvidos = []
    
    for item in lista_nomes:
        item_str = str(item).strip().lower()
        if item_str in colunas_disponiveis:
            resolvidos.append(item_str)
            continue
            
        if item_str in ["dem_roughness", "dem", "relevo"]:
            candidatos = [c for c in df_valid.columns if "dem_roughness" in c or "dem_amplitude" in c]
        else:
            candidatos = [c for c in df_valid.columns if c.startswith(item_str + "_") or c.startswith("frac_" + item_str + "_")]
            
        if candidatos:
            melhor_var = df_valid[candidatos].apply(lambda s: s.corr(df_valid["p_gord"])).abs().idxmax()
            r_val = df_valid[melhor_var].corr(df_valid["p_gord"])
            resolvidos.append(melhor_var)
            logging.info("  [Auto-Resolve] '%s' -> mapeado para a coluna campeã '%s' (r = %+.3f)", item, melhor_var, r_val)
            continue
            
        logging.warning("  [Aviso] Preditor '%s' não existe no dataset e foi desconsiderado.", item)
        
    return sorted(list(set(resolvidos)))


# =============================================================================
# 3. CARREGAMENTO DO DATASET E DAS COORDENADAS
# =============================================================================
def localizar_dataset_flexivel():
    candidatos = [
        Path("extracao_features_output/dataset_modelagem_curado.csv"),
        Path("dataset_modelagem_curado.csv"),
    ]
    for p in candidatos:
        if p.exists():
            logging.info("Dataset localizado em: %s", p.resolve())
            return p
    logging.error("Nenhum arquivo dataset_modelagem_curado.csv localizado!")
    sys.exit(1)


def carregar_dados_e_filtrar():
    dataset_path = localizar_dataset_flexivel()
    df = pd.read_csv(dataset_path)
    
    cols_prop = ["p_gord", "p_nat", "p_solo", "p_outros"]
    df["soma_proporcoes"] = df[cols_prop].sum(axis=1)
    df["erro_soma"] = (df["soma_proporcoes"] - 1.0).abs()
    
    validas = df[df["erro_soma"] <= TOLERANCIA_SOMA_PARCELA].copy().reset_index(drop=True)
    inconsistentes = df[df["erro_soma"] > TOLERANCIA_SOMA_PARCELA].copy()
    
    if not inconsistentes.empty:
        logging.info("Filtro: %d parcelas em quarentena (P%s) com soma divergente.",
                     len(inconsistentes), ", P".join(inconsistentes["id_parcela"].astype(str)))
                     
    coords_recuperadas = False
    candidatos_oof = [
        Path("modelagem_output/predicoes_out_of_fold_parcelas.csv"),
        Path("predicoes_out_of_fold_parcelas.csv"),
        Path("mapeamento_mascarado_output/auditoria_parcelas_dominio_e_aoa.csv")
    ]
    for cp in candidatos_oof:
        if cp.exists():
            try:
                df_prev = pd.read_csv(cp)
                if "id_parcela" in df_prev.columns and "x_utm" in df_prev.columns and "y_utm" in df_prev.columns:
                    sub_c = df_prev[["id_parcela", "x_utm", "y_utm"]].drop_duplicates("id_parcela")
                    validas = validas.merge(sub_c, on="id_parcela", how="left")
                    if "x_utm" in validas.columns and not validas["x_utm"].isna().any():
                        coords_recuperadas = True
                        break
            except Exception:
                pass
                
    if not coords_recuperadas or "x_utm" not in validas.columns:
        validas["x_utm"] = np.arange(len(validas)) * 50.0
        validas["y_utm"] = np.arange(len(validas)) * 50.0
        
    km = KMeans(n_clusters=5, random_state=RANDOM_SEED, n_init=20)
    validas["bloco_espacial"] = [f"Bloco {b+1}" for b in km.fit_predict(validas[["x_utm", "y_utm"]])]
    
    logging.info("Total de parcelas válidas prontas para tuning: %d.", len(validas))
    return validas


# =============================================================================
# 4. AVALIAÇÃO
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


def avaliar_modelo_sequencial(df_valid, features_list, params_dict):
    X = df_valid[features_list].values
    y = df_valid["p_gord"].values
    coords_xy = df_valid[["x_utm", "y_utm"]].values
    
    # 1. GroupKFold por Voo
    gkf_voo = GroupKFold(n_splits=len(df_valid["voo"].unique()))
    preds_oof_voo = np.zeros_like(y)
    r2_tr_folds = []
    rmse_tr_folds = []
    
    for tr, te in gkf_voo.split(X, y, groups=df_valid["voo"].values):
        rf = RandomForestRegressor(**params_dict, random_state=RANDOM_SEED, n_jobs=1)
        rf.fit(X[tr], y[tr])
        preds_oof_voo[te] = np.clip(rf.predict(X[te]), 0.0, 1.0)
        
        p_tr = np.clip(rf.predict(X[tr]), 0.0, 1.0)
        r2_tr_folds.append(r2_score(y[tr], p_tr))
        rmse_tr_folds.append(root_mean_squared_error(y[tr], p_tr))
        
    # 2. SpatialBlock CV (5 Folds)
    gkf_blk = GroupKFold(n_splits=5)
    preds_oof_blk = np.zeros_like(y)
    for tr, te in gkf_blk.split(X, y, groups=df_valid["bloco_espacial"].values):
        rf_b = RandomForestRegressor(**params_dict, random_state=RANDOM_SEED, n_jobs=1)
        rf_b.fit(X[tr], y[tr])
        preds_oof_blk[te] = np.clip(rf_b.predict(X[te]), 0.0, 1.0)

    r2_voo = float(r2_score(y, preds_oof_voo))
    rmse_voo = float(root_mean_squared_error(y, preds_oof_voo))
    mae_voo = float(mean_absolute_error(y, preds_oof_voo))
    mbe_voo = float(np.mean(preds_oof_voo - y))
    r_voo = float(np.corrcoef(y, preds_oof_voo)[0, 1])
    rho_voo = float(spearmanr(y, preds_oof_voo).statistic)
    ccc_voo = calcular_lins_ccc(y, preds_oof_voo)
    rpd_voo = float(np.std(y, ddof=1) / (rmse_voo + 1e-12))
    auc_voo = float(roc_auc_score((y > 0.05).astype(int), preds_oof_voo))
    f1_voo = float(f1_score((y >= 0.50).astype(int), (preds_oof_voo >= 0.50).astype(int), zero_division=0))
    moran_i, moran_p = calcular_morans_i_residuos(y - preds_oof_voo, coords_xy)
    
    r2_blk = float(r2_score(y, preds_oof_blk))
    rmse_blk = float(root_mean_squared_error(y, preds_oof_blk))
    mae_blk = float(mean_absolute_error(y, preds_oof_blk))
    ccc_blk = calcular_lins_ccc(y, preds_oof_blk)
    
    r2_tr_mean = float(np.mean(r2_tr_folds))
    rmse_tr_mean = float(np.mean(rmse_tr_folds))
    gap_r2 = r2_tr_mean - r2_voo
    gap_rmse = rmse_voo - rmse_tr_mean
    
    status_overfit = "CONTROLADO" if gap_r2 <= MAX_GAP_R2_OVERFIT else "ALERTA_OVERFIT"
    atingiu_meta = "SIM (<15%)" if rmse_voo < META_RMSE_ALVO else "NAO"
    
    # Feature Importance
    rf_full = RandomForestRegressor(**params_dict, random_state=RANDOM_SEED, n_jobs=1).fit(X, y)
    perm_full = permutation_importance(rf_full, X, y, n_repeats=5, random_state=RANDOM_SEED, n_jobs=1)
    
    importances = []
    for f_name, mdi_v, p_mean, p_std in zip(
        features_list, rf_full.feature_importances_, perm_full.importances_mean, perm_full.importances_std
    ):
        importances.append({
            "feature": f_name,
            "mdi_importance": round(float(mdi_v), 4),
            "perm_drop_r2_mean": round(float(p_mean), 4),
            "perm_drop_r2_std": round(float(p_std), 4)
        })
        
    metricas = {
        "RMSE_Voo": round(rmse_voo, 4),
        "MAE_Voo": round(mae_voo, 4),
        "R2_Voo": round(r2_voo, 4),
        "Lins_CCC_Voo": round(ccc_voo, 4),
        "Pearson_r_Voo": round(r_voo, 4),
        "Spearman_rho_Voo": round(rho_voo, 4),
        "Bias_MBE_Voo": round(mbe_voo, 4),
        "RPD_Voo": round(rpd_voo, 4),
        "AUC_Presenca_Voo": round(auc_voo, 4),
        "F1_Dominancia_Voo": round(f1_voo, 4),
        "Morans_I_Res": moran_i,
        "Morans_p_val": moran_p,
        "RMSE_SpatialBlock": round(rmse_blk, 4),
        "MAE_SpatialBlock": round(mae_blk, 4),
        "R2_SpatialBlock": round(r2_blk, 4),
        "Lins_CCC_SpatialBlock": round(ccc_blk, 4),
        "R2_Treino_InFold": round(r2_tr_mean, 4),
        "RMSE_Treino_InFold": round(rmse_tr_mean, 4),
        "Gap_Overfit_R2": round(gap_r2, 4),
        "Gap_Overfit_RMSE": round(gap_rmse, 4),
        "Status_Overfitting": status_overfit,
        "Atingiu_Meta_RMSE_15pct": atingiu_meta
    }
    return metricas, importances


# =============================================================================
# 5. MOTOR BATCH
# =============================================================================
def gerar_hash_configuracao(features_list, params_dict):
    payload = {
        "features": sorted(list(features_list)),
        "params": {k: params_dict[k] for k in sorted(params_dict.keys())}
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def executar_batch_sequencial(df_valid, max_runs=None):
    conjuntos_resolvidos = {}
    logging.info("--- Validando Conjuntos de Preditores ---")
    for nome_conj, lista_crua in CONJUNTOS_PREDITORES.items():
        logging.info("Analisando conjunto: '%s'...", nome_conj)
        feats_limpas = resolver_preditores_inteligente(lista_crua, df_valid)
        if len(feats_limpas) >= 2:
            conjuntos_resolvidos[nome_conj] = feats_limpas
            logging.info("  -> Conjunto '%s' validado com %d features: %s",
                         nome_conj, len(feats_limpas), feats_limpas)
        else:
            logging.warning("  -> Conjunto '%s' descartado por ter menos de 2 features válidas!", nome_conj)

    chaves_hp = list(GRID_HIPERPARAMETROS.keys())
    valores_hp = list(GRID_HIPERPARAMETROS.values())
    combinacoes_hp = [dict(zip(chaves_hp, prod)) for prod in itertools.product(*valores_hp)]
    
    total_planejado = len(conjuntos_resolvidos) * len(combinacoes_hp)
    logging.info("Total de conjuntos de preditores: %d", len(conjuntos_resolvidos))
    logging.info("Combinações de hiperparâmetros por conjunto: %d", len(combinacoes_hp))
    logging.info("Tamanho total da fila: %d simulações.", total_planejado)

    executados_ids = set()
    if HISTORICO_METRICAS_CSV.exists():
        try:
            df_hist_prev = pd.read_csv(HISTORICO_METRICAS_CSV)
            if "run_id" in df_hist_prev.columns:
                executados_ids = set(df_hist_prev["run_id"].astype(str).tolist())
                logging.info("CHECKPOINT: %d simulações já concluídas serão puladas.", len(executados_ids))
        except Exception:
            pass

    novas_execucoes = 0
    
    try:
        for nome_conj, lista_feats in conjuntos_resolvidos.items():
            for hp_dict in combinacoes_hp:
                run_id = gerar_hash_configuracao(lista_feats, hp_dict)
                
                if run_id in executados_ids:
                    continue
                    
                t_run = time.time()
                metricas, importances = avaliar_modelo_sequencial(df_valid, lista_feats, hp_dict)
                dt_run = time.time() - t_run
                
                reg_simulacao = {
                    "run_id": run_id,
                    "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "conjunto_nome": nome_conj,
                    "n_features": len(lista_feats),
                    "features_str": "; ".join(lista_feats),
                    **hp_dict,
                    **metricas,
                    "tempo_s": round(dt_run, 2)
                }
                
                df_row = pd.DataFrame([reg_simulacao])
                escrever_header_m = not HISTORICO_METRICAS_CSV.exists()
                df_row.to_csv(HISTORICO_METRICAS_CSV, mode="a", header=escrever_header_m, index=False, encoding="utf-8")
                
                imp_rows = []
                for imp_item in importances:
                    imp_rows.append({
                        "run_id": run_id,
                        "conjunto_nome": nome_conj,
                        "RMSE_Voo": metricas["RMSE_Voo"],
                        "R2_Voo": metricas["R2_Voo"],
                        **imp_item
                    })
                df_imp = pd.DataFrame(imp_rows)
                escrever_header_i = not HISTORICO_IMPORTANCE_CSV.exists()
                df_imp.to_csv(HISTORICO_IMPORTANCE_CSV, mode="a", header=escrever_header_i, index=False, encoding="utf-8")
                
                with open(LOG_EXECUCOES_JSONL, "a", encoding="utf-8") as f_json:
                    obj_log = {**reg_simulacao, "importances": importances}
                    f_json.write(json.dumps(obj_log, ensure_ascii=False) + "\n")
                    
                executados_ids.add(run_id)
                novas_execucoes += 1
                
                logging.info(
                    "[Run %s | %s] RMSE=%.4f | MAE=%.4f | R²=%.4f | CCC=%.4f | Gap_R²=%.3f (%s) [%.1fs]",
                    run_id, nome_conj, metricas["RMSE_Voo"], metricas["MAE_Voo"],
                    metricas["R2_Voo"], metricas["Lins_CCC_Voo"],
                    metricas["Gap_Overfit_R2"], metricas["Status_Overfitting"], dt_run
                )
                
                if max_runs is not None and novas_execucoes >= max_runs:
                    logging.info("Limite de %d novas execuções concluído.", max_runs)
                    return
                    
    except KeyboardInterrupt:
        logging.warning("[INTERRUPÇÃO PELO USUÁRIO]")
        logging.warning("%d novas simulações salvas no histórico. Rode novamente para continuar.", novas_execucoes)


# =============================================================================
# 6. RELATÓRIO E RANKING DE MODELOS SEM OVERFITTING
# =============================================================================
def consolidar_rankings_e_relatorio():
    if not HISTORICO_METRICAS_CSV.exists():
        return
        
    df_hist = pd.read_csv(HISTORICO_METRICAS_CSV).drop_duplicates(subset=["run_id"], keep="last")
    df_imp = pd.read_csv(HISTORICO_IMPORTANCE_CSV)
    
    df_controlados = df_hist[df_hist["Status_Overfitting"] == "CONTROLADO"].sort_values("RMSE_Voo", ascending=True)
    if df_controlados.empty:
        df_controlados = df_hist.sort_values("RMSE_Voo", ascending=True)
        
    top100_csv = OUTPUT_DIR / "top100_melhores_modelos_sem_overfit.csv"
    df_controlados.head(100).to_csv(top100_csv, index=False, encoding="utf-8")
    
    corte_top = df_hist["RMSE_Voo"].quantile(0.20)
    elite_ids = set(df_hist[df_hist["RMSE_Voo"] <= corte_top]["run_id"].tolist())
    df_imp_elite = df_imp[df_imp["run_id"].isin(elite_ids)]
    
    resumo_feats = df_imp_elite.groupby("feature").agg(
        Frequencia_Modelos_Elite=("run_id", "count"),
        Permutation_Drop_R2_Media=("perm_drop_r2_mean", "mean"),
        MDI_Importance_Media=("mdi_importance", "mean")
    ).sort_values("Permutation_Drop_R2_Media", ascending=False).reset_index()
    resumo_feats.to_csv(OUTPUT_DIR / "ranking_importancia_preditores_batch.csv", index=False, encoding="utf-8")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300, facecolor="white")
    sns.scatterplot(
        data=df_hist, x="Gap_Overfit_R2", y="RMSE_Voo", hue="Status_Overfitting",
        palette={"CONTROLADO": "#2ca02c", "ALERTA_OVERFIT": "#d95f02"}, alpha=0.75, s=55, ax=axes[0]
    )
    axes[0].axhline(META_RMSE_ALVO, color="red", linestyle="--", label=f"Meta RMSE ({META_RMSE_ALVO})")
    axes[0].axvline(MAX_GAP_R2_OVERFIT, color="gray", linestyle=":", label=f"Limite Gap ({MAX_GAP_R2_OVERFIT})")
    axes[0].set_title("Fronteira de Pareto: RMSE Espacial vs. Gap de Overfitting", weight="bold")
    axes[0].set_xlabel("Gap de Overfitting (R² Treino - R² CV)")
    axes[0].set_ylabel("RMSE Espacial (GroupKFold Voo)")
    axes[0].grid(False)
    axes[0].legend(loc="best", frameon=False)
    
    sns.barplot(data=resumo_feats.head(10), x="Permutation_Drop_R2_Media", y="feature", color="#2b5c8f", ax=axes[1])
    axes[1].set_title("Top 10 Preditores nos Modelos de Elite (Menor RMSE)", weight="bold")
    axes[1].set_xlabel("Queda Média no R² após Permutação")
    axes[1].set_ylabel("Preditor")
    axes[1].grid(False)
    
    fig.savefig(FIGURES_DIR / "fronteira_pareto_e_ranking_preditores.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    
    md_path = OUTPUT_DIR / "relatorio_tuning_batch.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Otimização em Batch e Exploração de Preditores\n\n")
        f.write(f"- **Total de Simulações Gravadas no Histórico:** {len(df_hist)}\n")
        f.write(f"- **Menor RMSE Espacial por Voo Alcançado:** `{df_hist['RMSE_Voo'].min():.4f}`\n")
        f.write(f"- **Menor RMSE em Blocos Espaciais:** `{df_hist['RMSE_SpatialBlock'].min():.4f}`\n")
        f.write(f"- **Menor MAE Espacial Alcançado:** `{df_hist['MAE_Voo'].min():.4f}`\n\n")
        f.write("## 1. Top 10 Configurações de Modelos (Overfitting Controlado)\n\n")
        cols_md = [
            "run_id", "conjunto_nome", "n_features", "RMSE_Voo", "MAE_Voo", "R2_Voo",
            "Lins_CCC_Voo", "Gap_Overfit_R2", "max_depth", "min_samples_leaf",
            "max_features", "criterion", "features_str"
        ]
        f.write(df_controlados.head(10)[cols_md].to_markdown(index=False))
        f.write("\n\n## 2. Ranking Consolidado de Preditores nos melhores Modelos\n\n")
        f.write(resumo_feats.to_markdown(index=False))
        f.write("\n")
        
    logging.info("Rankings e relatório compilados com sucesso em: %s", OUTPUT_DIR)


# =============================================================================
# FLUXO PRINCIPAL
# =============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Motor de Tuning em Batch")
    parser.add_argument("--max-runs", type=int, default=None,
                        help="Limita a quantidade de novas simulações nesta rodada.")
    args = parser.parse_args()
    
    setup_environment()
    df_valid = carregar_dados_e_filtrar()
    executar_batch_sequencial(df_valid, max_runs=args.max_runs)
    consolidar_rankings_e_relatorio()
    logging.info("Execução finalizada com sucesso!")


if __name__ == "__main__":
    main()