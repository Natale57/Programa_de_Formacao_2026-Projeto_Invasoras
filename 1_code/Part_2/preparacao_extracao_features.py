import sys
import struct
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
from scipy.stats import skew
import pyproj
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.features import geometry_mask
except ImportError:
    print("ERRO: 'rasterio' não instalado. Ative o ambiente com: conda activate eco-env")
    sys.exit(1)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Visual dos plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.titlesize": 13,
    "figure.autolayout": True
})

# =============================================================================
# 1. CONFIGURAÇÕES
# =============================================================================
BASE_DIR = Path(".")
ORTHO_DIR = BASE_DIR / "prc" / "orthomosaic"
DEM_DIR = BASE_DIR / "prc" / "dem"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
OUTPUT_DIR = BASE_DIR / "extracao_features_output"
FIGURES_DIR = OUTPUT_DIR / "figuras"

CRS_METRICO = "EPSG:31983"  
RES_ORTHO_M = 0.03          # 3.0 cm/pixel
RES_DEM_M = 0.12            # 12.0 cm/pixel
BUFFER_DIST_M = -0.15       # -15 cm de buffer interno
TOLERANCIA_SOMA = 0.015     # Tolerância de 1.5% para integridade composicional

# Índices espectrais estritamente positivos
INDICES_POSITIVOS = ["ndvi", "ndre", "gndvi", "rgri", "ari2"]

MAPEAMENTO_VOOS = {
    "Voo 1": {"range": range(1, 10),  "ortho": "mirafloresp1-9.tif",   "dem": "mirafloresp1-9_dem.tif"},
    "Voo 2": {"range": range(10, 20), "ortho": "mirafloresp10-19.tif", "dem": "mirafloresp10-19_dem.tif"},
    "Voo 3": {"range": range(20, 35), "ortho": "mirafloresp20-34.tif", "dem": "mirafloresp20-34_dem.tif"},
    "Voo 4": {"range": range(35, 37), "ortho": "mirafloresp35-36.tif", "dem": "mirafloresp35-36_dem.tif"},
    "Voo 5": {"range": range(37, 43), "ortho": "mirafloresp37-42.tif", "dem": "mirafloresp37-42_dem.tif"},
    "Voo 6": {"range": range(43, 51), "ortho": "mirafloresp43-50.tif", "dem": "mirafloresp43-50_dem.tif"},
}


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
            logging.FileHandler(OUTPUT_DIR / "execucao_extracao.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente de extração inicializado em: %s", OUTPUT_DIR.resolve())


# =============================================================================
# 2. AUDITORIA DE INVARIÂNCIA DE ESCALA RADIOMÉTRICA
# =============================================================================
def checar_invariancia_radiometrica(fator_k=1.5):
    """
    Verifica matematicamente se todas as fórmulas dos índices espectrais
    são estritamente invariantes a variações na iluminação/brilho solar entre voos.
    Simula uma perturbação multiplicativa k (ex: +50% de irradiância).
    """
    logging.info("Executando teste formal de invariância radiométrica (perturbação k = %.2f)...", fator_k)
    
    np.random.seed(42)
    b1 = np.random.uniform(20000, 45000, (40, 40))
    b2 = np.random.uniform(20000, 45000, (40, 40))
    b3 = np.random.uniform(15000, 35000, (40, 40))
    b4 = np.random.uniform(800, 2500, (40, 40))     # MS-Green
    b5 = np.random.uniform(900, 3000, (40, 40))     # MS-Red
    b6 = np.random.uniform(2000, 5000, (40, 40))    # MS-RedEdge
    b7 = np.random.uniform(3500, 7500, (40, 40))    # MS-NIR

    def calc_indices(b1_in, b2_in, b3_in, b4_in, b5_in, b6_in, b7_in):
        ndvi = (b7_in - b5_in) / (b7_in + b5_in + 1e-12)
        ndre = (b7_in - b6_in) / (b7_in + b6_in + 1e-12)
        gndvi = (b7_in - b4_in) / (b7_in + b4_in + 1e-12)
        rgri = b5_in / (b4_in + 1e-12)
        ari2 = (b7_in / (b4_in + 1e-12)) - (b7_in / (b6_in + 1e-12))
        
        rgb_sum = b1_in + b2_in + b3_in + 1e-12
        exg = (2.0 * b2_in - b1_in - b3_in) / rgb_sum
        ngrdi = (b2_in - b1_in) / (b2_in + b1_in + 1e-12)
        return {"ndvi": ndvi, "ndre": ndre, "gndvi": gndvi, "rgri": rgri, "ari2": ari2, "exg": exg, "ngrdi": ngrdi}

    base = calc_indices(b1, b2, b3, b4, b5, b6, b7)
    perturbado = calc_indices(b1*fator_k, b2*fator_k, b3*fator_k, b4*fator_k, b5*fator_k, b6*fator_k, b7*fator_k)
    
    certificados = []
    todos_passaram = True
    for nome in base:
        diff_max = float(np.max(np.abs(base[nome] - perturbado[nome])))
        passou = diff_max < 1e-6
        if not passou:
            todos_passaram = False
            logging.warning("Índice %s falhou no teste de invariância (Max Diff = %.2e)", nome.upper(), diff_max)
        certificados.append({
            "Indice": nome.upper(),
            "Max_Diff_k1.5": f"{diff_max:.2e}",
            "Invariante": "SIM (100%)" if passou else "NAO"
        })
        
    df_cert = pd.DataFrame(certificados)
    logging.info("Resultado da auditoria de escala:\n%s", df_cert.to_string(index=False))
    return df_cert


# =============================================================================
# 3. EXTRAÇÃO DE MOMENTOS ZONAIS ESTADÍSTICOS, DISPERSÕES E MICRO-RELEVO
# =============================================================================
def extrair_momentos_zonais(arr, prefixo, calcular_dispersao_relativa=False):
    """
    Calcula momentos estatísticos centrais, quantis robustos e dispersões relativas
    """
    vals = arr[~np.isnan(arr)]
    if len(vals) < 5:
        res = {
            f"{prefixo}_mean": np.nan, f"{prefixo}_std": np.nan, f"{prefixo}_median": np.nan,
            f"{prefixo}_iqr": np.nan, f"{prefixo}_p10": np.nan, f"{prefixo}_p90": np.nan,
            f"{prefixo}_skew": np.nan
        }
        if calcular_dispersao_relativa:
            res[f"{prefixo}_cv"] = np.nan
            res[f"{prefixo}_rcvq"] = np.nan
        return res

    p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals))
    median_val = float(p50)
    iqr_val = float(p75 - p25)

    res = {
        f"{prefixo}_mean": round(mean_val, 5),
        f"{prefixo}_std": round(std_val, 5),
        f"{prefixo}_median": round(median_val, 5),
        f"{prefixo}_iqr": round(iqr_val, 5),
        f"{prefixo}_p10": round(float(p10), 5),
        f"{prefixo}_p90": round(float(p90), 5),
        f"{prefixo}_skew": round(float(skew(vals)), 5)
    }

    if calcular_dispersao_relativa:
        cv_val = std_val / (abs(mean_val) + 1e-8)
        rcvq_val = iqr_val / (abs(median_val) + 1e-8)
        res[f"{prefixo}_cv"] = round(float(cv_val), 5)
        res[f"{prefixo}_rcvq"] = round(float(rcvq_val), 5)

    return res


def extrair_metricas_microrelevo_dem(dem_arr, dx=0.12, dy=0.12):
    """
    Calcula a rugosidade topográfica do dossel via ajuste de plano linear 2D:
      - dem_roughness_std: desvio padrão dos resíduos verticais após remoção da tendência planar (m);
      - dem_amplitude_p95_p05: amplitude vertical do micro-relevo (P95 - P05 dos resíduos em metros).
    """
    valid_mask = ~np.isnan(dem_arr)
    vals = dem_arr[valid_mask]
    if len(vals) < 16:
        return {
            "dem_roughness_std": np.nan,
            "dem_amplitude_p95_p05": np.nan
        }
        
    rows, cols = np.where(valid_mask)
    X = cols * dx
    Y = rows * dy
    Z = dem_arr[rows, cols]
    
    A = np.column_stack([X, Y, np.ones_like(X)])
    coeffs, _, _, _ = np.linalg.lstsq(A, Z, rcond=None)
    plane = coeffs[0] * X + coeffs[1] * Y + coeffs[2]
    residuals = Z - plane
    
    roughness_std = float(np.std(residuals))
    p05, p95 = np.percentile(residuals, [5, 95])
    amplitude = float(p95 - p05)
    
    return {
        "dem_roughness_std": round(roughness_std, 4),
        "dem_amplitude_p95_p05": round(amplitude, 4)
    }


# =============================================================================
# 4. RECORTE POR PARCELA EM REPROJEÇÃO MÉTRICA
# =============================================================================
def recortar_raster(src, geom_utm, target_res):
    minx, miny, maxx, maxy = geom_utm.bounds
    dst_w = max(1, int(np.round((maxx - minx) / target_res)))
    dst_h = max(1, int(np.round((maxy - miny) / target_res)))
    dst_transform = from_bounds(minx, miny, maxx, maxy, dst_w, dst_h)
    
    src_bounds = transform_bounds(CRS_METRICO, src.crs, minx - 0.5, miny - 0.5, maxx + 0.5, maxy + 0.5)
    window = src.window(*src_bounds).round_offsets().round()
    window = window.intersection(Window(0, 0, src.width, src.height))
    
    if window.width <= 0 or window.height <= 0:
        return None, None
        
    src_data = src.read(window=window)
    dst_data = np.zeros((src.count, dst_h, dst_w), dtype=np.float32)
    nodata_val = src.nodata if src.nodata is not None else 65535
    
    reproject(
        source=src_data,
        destination=dst_data,
        src_transform=src.window_transform(window),
        src_crs=src.crs,
        dst_transform=dst_transform,
        dst_crs=CRS_METRICO,
        resampling=Resampling.bilinear,
        src_nodata=nodata_val,
        dst_nodata=np.nan
    )
    
    mask_in = geometry_mask(
        [geom_utm],
        transform=dst_transform,
        invert=True,
        out_shape=(dst_h, dst_w),
        all_touched=False
    )
    dst_data[:, ~mask_in] = np.nan
    return dst_data, dst_transform


# =============================================================================
# 5. CARREGAMENTO DO SHAPEFILE E FILTRAGEM DE PARCELAS VÁLIDAS
# =============================================================================
def carregar_shapefile_e_filtrar_validas():
    try:
        gdf_parc = gpd.read_file(SHP_PATH)
        gdf_parc.columns = [c.lower() for c in gdf_parc.columns]
        if gdf_parc.crs is None:
            gdf_parc.set_crs("EPSG:4326", inplace=True)
        gdf_utm = gdf_parc.to_crs(CRS_METRICO)
    except Exception as e:
        logging.warning("Leitura via GeoPandas falhou (%s). Ativando leitor binário puro...", e)
        shp_p = Path(SHP_PATH)
        dbf_p = shp_p.with_suffix(".dbf")
        records = []
        with open(dbf_p, "rb") as fd:
            hdr = fd.read(32)
            n_recs = struct.unpack("<I", hdr[4:8])[0]
            hdr_len = struct.unpack("<H", hdr[8:10])[0]
            rec_len = struct.unpack("<H", hdr[10:12])[0]
            fields = []
            while fd.tell() < hdr_len - 1:
                f = fd.read(32)
                if not f or f[0] == 0x0D:
                    break
                fields.append((f[:11].split(b'\x00')[0].decode("latin1", errors="ignore").strip().lower(), f[16]))
            fd.seek(hdr_len)
            for idx_r in range(n_recs):
                b = fd.read(rec_len)
                if not b or b[0] == 0x2A:
                    continue
                off = 1
                d = {}
                for fn, fl in fields:
                    val = b[off : off + fl].decode("latin1", errors="ignore").strip()
                    try:
                        d[fn] = float(val) if "." in val else int(val)
                    except ValueError:
                        d[fn] = val
                    off += fl
                records.append(d)
                
        geoms = []
        trans = pyproj.Transformer.from_crs("EPSG:4326", CRS_METRICO, always_xy=True)
        with open(shp_p, "rb") as fs:
            fs.seek(100)
            while True:
                hdr = fs.read(8)
                if len(hdr) < 8:
                    break
                _, clen = struct.unpack(">ii", hdr)
                content = fs.read(clen * 2)
                stype = struct.unpack("<i", content[0:4])[0]
                if stype in (5, 15, 25):
                    nparts, npts = struct.unpack("<ii", content[36:44])
                    pts_off = 44 + 4 * nparts
                    pts = [struct.unpack("<dd", content[pts_off + i*16 : pts_off + (i+1)*16]) for i in range(npts)]
                    pts_utm = [trans.transform(p[0], p[1]) for p in pts]
                    geoms.append(Polygon(pts_utm))
                else:
                    geoms.append(None)
                    
        df_shp = pd.DataFrame(records)
        gdf_utm = gpd.GeoDataFrame(df_shp, geometry=geoms, crs=CRS_METRICO)

    # Auditoria de integridade (soma tem que ser 100% )
    cols_prop = ["p_gord", "p_nat", "p_solo", "p_outros"]
    gdf_utm["soma_proporcoes"] = gdf_utm[cols_prop].sum(axis=1)
    gdf_utm["erro_soma"] = (gdf_utm["soma_proporcoes"] - 1.0).abs()
    
    inconsistentes = gdf_utm[gdf_utm["erro_soma"] > TOLERANCIA_SOMA].copy()
    validas = gdf_utm[gdf_utm["erro_soma"] <= TOLERANCIA_SOMA].copy().reset_index(drop=True)
    
    if not inconsistentes.empty:
        logging.warning("FILTRO: %d parcelas colocadas de lado por soma inconsistente:", len(inconsistentes))
        for _, r in inconsistentes.iterrows():
            logging.warning("  -> Parcela P%s: soma = %.3f (p_gord=%.2f, p_nat=%.2f, p_solo=%.2f, p_outros=%.3f)",
                            str(r["id_parcela"]), r["soma_proporcoes"], r["p_gord"], r["p_nat"], r["p_solo"], r["p_outros"])
        quarentena_csv = OUTPUT_DIR / "parcelas_inconsistentes.csv"
        inconsistentes.drop(columns=["geometry"], errors="ignore").to_csv(quarentena_csv, index=False, encoding="utf-8")
        logging.info("Parcelas inconsistentes registradas em: %s", quarentena_csv)
        
    logging.info("Parcelas válidas aprovadas para extração: %d parcelas.", len(validas))
    return validas, inconsistentes


# =============================================================================
# 6. PROCESSAMENTO E MONTAGEM DA BASE CURADA (APENAS PARCELAS VÁLIDAS)
# =============================================================================
def processar_dataset():
    gdf_validas, gdf_inconsistentes = carregar_shapefile_e_filtrar_validas()
    
    gdf_validas["area_original_m2"] = round(gdf_validas.geometry.area, 2)
    gdf_buffered = gdf_validas.copy()
    gdf_buffered["geometry"] = gdf_validas.geometry.buffer(BUFFER_DIST_M)
    gdf_buffered["area_buffer_m2"] = round(gdf_buffered.geometry.area, 2)
    
    registros_dataset = []
    
    for nome_voo, config in MAPEAMENTO_VOOS.items():
        ortho_path = ORTHO_DIR / config["ortho"]
        dem_path = DEM_DIR / config["dem"]
        
        if not ortho_path.exists() or not dem_path.exists():
            logging.error("Arquivos do %s não localizados em disco!", nome_voo)
            continue
            
        logging.info(">>> Processando %s (Apenas parcelas válidas)...", nome_voo)
        
        with rasterio.open(ortho_path) as src_ortho, rasterio.open(dem_path) as src_dem:
            for p_num in config["range"]:
                idx_matches = gdf_buffered.index[gdf_buffered["id_parcela"].astype(str).str.extract(r'(\d+)')[0].astype(float) == p_num].tolist()
                if not idx_matches:
                    continue
                
                p_idx = idx_matches[0]
                row_parc = gdf_buffered.iloc[p_idx]
                geom_p = row_parc.geometry
                
                ortho_crop, _ = recortar_raster(src_ortho, geom_p, RES_ORTHO_M)
                dem_crop, _ = recortar_raster(src_dem, geom_p, RES_DEM_M)
                
                if ortho_crop is None or dem_crop is None:
                    logging.error("Falha ao recortar dados da Parcela P%d!", p_num)
                    continue
                
                b1 = ortho_crop[0]  # RGB-Red
                b2 = ortho_crop[1]  # RGB-Green
                b3 = ortho_crop[2]  # RGB-Blue
                b4 = ortho_crop[3]  # MS-Green
                b5 = ortho_crop[4]  # MS-Red
                b6 = ortho_crop[5]  # MS-RedEdge
                b7 = ortho_crop[6]  # MS-NIR
                
                valid_px = (
                    ~np.isnan(b4) & ~np.isnan(b5) & ~np.isnan(b6) & ~np.isnan(b7) &
                    (b4 > 0) & (b4 < 65530) & (b5 > 0) & (b5 < 65530) &
                    (b6 > 0) & (b6 < 65530) & (b7 > 0) & (b7 < 65530)
                )
                
                scale_ms = 10000.0
                g_ref = np.where(valid_px, b4 / scale_ms, np.nan)
                r_ref = np.where(valid_px, b5 / scale_ms, np.nan)
                re_ref = np.where(valid_px, b6 / scale_ms, np.nan)
                nir_ref = np.where(valid_px, b7 / scale_ms, np.nan)
                
                # 7 Índices Espectrais Invariantes
                ndvi = (nir_ref - r_ref) / (nir_ref + r_ref + 1e-8)
                ndre = (nir_ref - re_ref) / (nir_ref + re_ref + 1e-8)
                gndvi = (nir_ref - g_ref) / (nir_ref + g_ref + 1e-8)
                rgri = r_ref / (g_ref + 1e-8)
                ari2 = (nir_ref / (g_ref + 1e-8)) - (nir_ref / (re_ref + 1e-8))
                
                rgb_sum = b1 + b2 + b3 + 1e-8
                exg = np.where(valid_px, (2.0 * b2 - b1 - b3) / rgb_sum, np.nan)
                ngrdi = np.where(valid_px, (b2 - b1) / (b2 + b1 + 1e-8), np.nan)
                
                rec = {
                    "id_parcela": p_num,
                    "voo": nome_voo,
                    "p_gord": float(row_parc.get("p_gord", np.nan)),
                    "p_nat": float(row_parc.get("p_nat", np.nan)),
                    "p_solo": float(row_parc.get("p_solo", np.nan)),
                    "p_outros": float(row_parc.get("p_outros", np.nan)),
                    "area_original_m2": float(row_parc.get("area_original_m2", np.nan)),
                    "area_buffer_m2": float(row_parc.get("area_buffer_m2", np.nan)),
                    "n_pixels_validos_3cm": int(np.sum(valid_px))
                }
                
                indices_dict = {
                    "ndvi": ndvi, "ndre": ndre, "gndvi": gndvi,
                    "rgri": rgri, "ari2": ari2, "exg": exg, "ngrdi": ngrdi
                }
                for prefixo, arr_var in indices_dict.items():
                    eh_positivo = prefixo in INDICES_POSITIVOS
                    rec.update(extrair_momentos_zonais(arr_var, prefixo, calcular_dispersao_relativa=eh_positivo))
                    
                valid_ndvi = ndvi[valid_px]
                n_tot = len(valid_ndvi)
                if n_tot > 0:
                    rec["frac_ndvi_lt_025"] = round(float(np.sum(valid_ndvi < 0.25) / n_tot), 4)
                    rec["frac_ndvi_025_055"] = round(float(np.sum((valid_ndvi >= 0.25) & (valid_ndvi < 0.55)) / n_tot), 4)
                    rec["frac_ndvi_ge_055"] = round(float(np.sum(valid_ndvi >= 0.55) / n_tot), 4)
                else:
                    rec["frac_ndvi_lt_025"] = rec["frac_ndvi_025_055"] = rec["frac_ndvi_ge_055"] = np.nan

                dem_vals = dem_crop[0]
                dem_vals = np.where((dem_vals > -500) & (dem_vals < 5000), dem_vals, np.nan)
                rec.update(extrair_metricas_microrelevo_dem(dem_vals, dx=RES_DEM_M, dy=RES_DEM_M))
                
                registros_dataset.append(rec)

    df_final = pd.DataFrame(registros_dataset).sort_values("id_parcela").reset_index(drop=True)
    csv_path = OUTPUT_DIR / "dataset_modelagem_curado.csv"
    df_final.to_csv(csv_path, index=False, encoding="utf-8")
    logging.info("Dataset curado exportado: %s (%d parcelas válidas x %d colunas)",
                 csv_path, len(df_final), len(df_final.columns))
    
    return df_final, gdf_inconsistentes


# =============================================================================
# 7. GERAÇÃO DE RELATÓRIOS
# =============================================================================
def classificar_eixo_biofisico(feat_name):
    """Atribui o eixo biofísico / estrutural correspondente à feature."""
    if "rgri" in feat_name:
        return "Heterogeneidade e Dispersão da Razão Red/Green (Pigmentação / Senescência)"
    elif "ari2" in feat_name:
        return "Concentração de Antocianina Invariante (Folhas e Inflorescências Arroxeadas)"
    elif "frac_ndvi" in feat_name:
        return "Cobertura Fracionária de Biomassa Densa (Fechamento do Dossel)"
    elif "dem_" in feat_name:
        return "Micro-Relevo e Arquitetura Tridimensional Vertical do Dossel (DEM 12 cm)"
    elif "exg_" in feat_name:
        return "Excesso de Verde / Palhada Seca e Colmos Não-Verdes (RGB)"
    elif "gndvi" in feat_name:
        return "Vigor Fotossintético Basal / Mínimo Verde-NIR"
    elif "ngrdi" in feat_name:
        return "Cromaticidade Visual e Contraste Verde-Vermelho"
    elif "ndre" in feat_name:
        return "Granulação Estrutural e Rugosidade de Borda do Vermelho (Red-Edge)"
    elif "ndvi" in feat_name:
        return "Biomassa Fotossintética Geral"
    else:
        return "Espectral / Estrutural"


def selecionar_10_preditores_ortogonais(df_valid, target_col="p_gord", max_corr=0.9, k=10):
    """
    Seleciona 10 preditores representativos maximizando correlação com p_gord e garantindo colinearidade mútua <= max_corr entre todos os pares.
    """
    colunas_ignorar = [
        "id_parcela", "voo", "p_gord", "p_nat", "p_solo", "p_outros",
        "area_original_m2", "area_buffer_m2", "n_pixels_validos_3cm"
    ]
    feats = [c for c in df_valid.select_dtypes(include=[np.number]).columns if c not in colunas_ignorar]
    
    corrs = df_valid[feats].apply(lambda s: s.corr(df_valid[target_col]))
    abs_corrs = corrs.abs().sort_values(ascending=False)
    
    selecionados = []
    for f in abs_corrs.index:
        if len(selecionados) == 0:
            selecionados.append(f)
        else:
            max_c = df_valid[selecionados].apply(lambda s: s.corr(df_valid[f])).abs().max()
            if max_c <= max_corr:
                selecionados.append(f)
        if len(selecionados) >= k:
            break
            
    df_rec = pd.DataFrame([
        {
            "Ordem_Prioridade": idx + 1,
            "Preditor": f,
            "Pearson_r": round(float(corrs[f]), 4),
            "Abs_r": round(float(abs_corrs[f]), 4),
            "Eixo_Biofisico": classificar_eixo_biofisico(f),
        }
        for idx, f in enumerate(selecionados)
    ])
    return df_rec


def gerar_relatorios_e_matriz_top(df_valid, df_cert, gdf_inconsistentes):
    logging.info("Compilando rankings e matrizes de correlação...")
    
    colunas_ignorar = [
        "id_parcela", "voo", "p_gord", "p_nat", "p_solo", "p_outros",
        "area_original_m2", "area_buffer_m2", "n_pixels_validos_3cm"
    ]
    feats = [c for c in df_valid.select_dtypes(include=[np.number]).columns if c not in colunas_ignorar]
    
    corrs = df_valid[feats].apply(lambda s: s.corr(df_valid["p_gord"]))
    abs_corrs = corrs.abs()
    
    # 1. Ranking de todos os preditores ordenado por módulo
    df_ranking_all = pd.DataFrame({
        "Rank": range(1, len(feats) + 1),
        "Feature": abs_corrs.sort_values(ascending=False).index,
        "Pearson_r": [round(float(corrs[f]), 4) for f in abs_corrs.sort_values(ascending=False).index],
        "Abs_r": [round(float(abs_corrs[f]), 4) for f in abs_corrs.sort_values(ascending=False).index],
        "Direcao": ["Positiva (+)" if corrs[f] >= 0 else "Negativa (-)" for f in abs_corrs.sort_values(ascending=False).index],
        #"Eixo_Biofisico": [classificar_eixo_biofisico(f) for f in abs_corrs.sort_values(ascending=False).index]
    })
    
    ranking_csv_path = OUTPUT_DIR / "ranking_correlacoes_todos_preditores.csv"
    df_ranking_all.to_csv(ranking_csv_path, index=False, encoding="utf-8")
    logging.info("Ranking completo de correlações salvo em: %s (%d preditores)", ranking_csv_path, len(df_ranking_all))
    
    ranking_md_path = OUTPUT_DIR / "relatorio_ranking_correlacoes.md"
    with open(ranking_md_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Correlações com a Invasão (`p_gord`)\n\n")
        f.write("**Projeto:** Predição de Invasão de Capim-Gordura (*Melinis minutiflora*) via UAV\n")
        f.write(f"**Amostras Utilizadas:** {len(df_valid)} parcelas válidas íntegras\n")
        f.write(f"**Data da Geração:** {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}\n\n")
        f.write("---\n\n")
        f.write("## Tabela de Correlações de Todos os 64 Preditores (Ordenada por Módulo |r|)\n\n")
        f.write(df_ranking_all.to_markdown(index=False))
        f.write("\n")
    logging.info("Relatório separado em Markdown salvo em: %s", ranking_md_path)

    # 2. Matriz de correlação dos top preditores
    count = 30
    top_features = df_ranking_all.head(count)["Feature"].tolist()
    matriz_top = df_valid[top_features].corr()
    
    matriz_csv_path = OUTPUT_DIR / "matriz_correlacao_top_preditores.csv"
    matriz_top.round(4).to_csv(matriz_csv_path, encoding="utf-8")
    logging.info("Matriz de correlação dos Top %d salva em: %s", count, matriz_csv_path)
    
    fig_mat, ax_mat = plt.subplots(figsize=(12, 10), dpi=300, facecolor="white")
    sns.heatmap(
        matriz_top,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax_mat,
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Correlação de Pearson (r)"},
        annot_kws={"size": 7.5}
    )
    ax_mat.set_title(
        f"Matriz de Correlação entre os Top {count} Preditores com Maior |r| com p_gord (N = {len(df_valid)})",
        fontsize=11, weight="bold", pad=12
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    fig_mat_path = FIGURES_DIR / "matriz_correlacao_top.png"
    fig_mat.savefig(fig_mat_path, bbox_inches="tight", facecolor="white")
    plt.close(fig_mat)
    logging.info(f"Figura da matriz Top {count} salva em: %s", fig_mat_path)

    fig_bar, ax_bar = plt.subplots(figsize=(9, 6), dpi=300)
    top_corrs = corrs[top_features].sort_values()
    cores_bar = ["#d95f02" if x < 0 else "#2b5c8f" for x in top_corrs]
    top_corrs.plot(kind="barh", ax=ax_bar, color=cores_bar, width=0.65)
    ax_bar.axvline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_bar.set_title(f"Top {count} Preditores: Coeficiente de Correlação de Pearson com p_gord", pad=12)
    ax_bar.set_xlabel("Correlação Linear (r)")
    fig_bar.savefig(FIGURES_DIR / "ranking_correlacoes_top.png", bbox_inches="tight")
    plt.close(fig_bar)

    # 3. Recomendação dos 10 Preditores Ortogonais
    max_corr = 0.6
    df_recom_10 = selecionar_10_preditores_ortogonais(df_valid, max_corr=max_corr, k=10)
    recom_csv_path = OUTPUT_DIR / "recomendacao_10_preditores_ortogonais.csv"
    df_recom_10.to_csv(recom_csv_path, index=False, encoding="utf-8")
    logging.info("Recomendação dos 10 preditores ortogonais salva em: %s", recom_csv_path)

    # 4. Relatório Geral markdown
    md_path = OUTPUT_DIR / "relatorio_extracao.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Extração, Curadoria e Engenharia de Features\n\n")
        f.write("**Projeto:** Predição de Invasão de Capim-Gordura\n")
        f.write("**Localização:** Chapada dos Veadeiros - GO\n")
        f.write(f"**Data da Extração:** {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}\n\n")
        f.write("---\n\n")
        
        f.write("## 1. Controle de Qualidade e Parcelas Válidas\n\n")
        f.write(f"- **Total de Parcelas no Shapefile Original:** {len(df_valid) + len(gdf_inconsistentes)}\n")
        f.write(f"- **Parcelas Íntegras Aprovadas e Processadas (`|soma - 1.0| <= 0.015`):** **{len(df_valid)}**\n")
        if not gdf_inconsistentes.empty:
            ids_inc = [f"P{int(x)}" for x in gdf_inconsistentes["id_parcela"].tolist()]
            f.write(f"- **Parcelas Inconsistentes (`parcelas_inconsistentes.csv`):** **{len(gdf_inconsistentes)}** ({', '.join(ids_inc)})\n")
        f.write(f"- **Resolução Espacial:** 3.0 cm/pixel (Ortomosaico) e 12.0 cm/pixel (DEM) em SIRGAS 2000 / UTM 23S.\n")
        f.write(f"- **Buffer Interno:** -15 cm (área média amostrada de ~22.1 m² por parcela).\n\n")
        
        f.write("## 2. Certificado de Invariância de Escala Radiométrica\n\n")
        f.write("Teste de perturbação multiplicativa de irradiância ($k = 1.50$):\n\n")
        f.write(df_cert.to_markdown(index=False))
        f.write("\n\n")
        
        f.write("## 3. Matriz de Correlação dos Top Preditores com Maior |r|\n\n")
        f.write("Matriz de intercorrelação mútua calculada sobre as parcelas válidas (ver heatmap em `figuras/matriz_correlacao_top.png`):\n\n")
        f.write(matriz_top.round(2).to_markdown())
        f.write("\n\n")
        
        f.write("## 4. Recomendação dos 10 Preditores Ortogonais\n\n")
        f.write("Para evitar instabilidade e multicolinearidade excessiva, aplicou-se o algoritmo de seleção ortogonal gulosa ")
        f.write(f"garantindo que nenhum par de preditores apresente colinearidade mútua $|r| > {max_corr}$. ")
        f.write("Abaixo estão os **10 preditores representativos recomendados**, ordenados por correlacão com p_gord:\n\n")
        
        cols_show_rec = ["Ordem_Prioridade", "Preditor", "Pearson_r", "Eixo_Biofisico"]
        f.write(df_recom_10[cols_show_rec].to_markdown(index=False))
            
        f.write("\n\n")
        f.write("## 5. Arquivos Gerados Nesta Etapa\n\n")
        f.write("- `dataset_modelagem_curado.csv`: Tabela com as parcelas válidas e features.\n")
        f.write("- `ranking_correlacoes_todos_preditores.csv`: Ranking de todos os preditores ordenados por |r|.\n")
        f.write("- `relatorio_ranking_correlacoes.md`: Relatório completo em Markdown do ranking.\n")
        f.write("- `matriz_correlacao_top_preditores.csv`: Matriz de colinearidade 15x15.\n")
        f.write("- `recomendacao_10_preditores_ortogonais.csv`: Tabela das 10 variáveis recomendadas.\n")
        f.write("- `figuras/ranking_correlacoes_top.png`: Gráfico de barras do Top preditores.\n")
        f.write("- `figuras/matriz_correlacao_top.png`: Heatmap de correlação mútua dos Top preditores.\n")

    logging.info("Relatório executivo compilado com sucesso em: %s", md_path)


# =============================================================================
# FLUXO PRINCIPAL
# =============================================================================
def main():
    print("""
=======================================================================
 PIPELINE DE EXTRAÇÃO E CURADORIA COM PARCELAS VÁLIDAS
=======================================================================
    """)
    setup_environment()
    df_cert = checar_invariancia_radiometrica(fator_k=1.5)
    df_validas, gdf_inconsist = processar_dataset()
    gerar_relatorios_e_matriz_top(df_validas, df_cert, gdf_inconsist)
    logging.info(f"Processamento finalizado com sucesso! Arquivos disponíveis em {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()