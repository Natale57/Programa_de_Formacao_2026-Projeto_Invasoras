import sys
import struct
import argparse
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
import matplotlib.gridspec as gridspec

try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.features import geometry_mask
except ImportError:
    print("ERRO: 'rasterio' não instalado. Ative o ambiente: conda activate eco-env")
    sys.exit(1)

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "figure.titlesize": 13.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

# =============================================================================
# 1. DIRETÓRIOS E CONFIGURAÇÕES
# =============================================================================
BASE_DIR = Path(".")
DATASET_PATH = BASE_DIR / "extracao_features_output" / "dataset_modelagem_curado.csv"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
ORTHO_DIR = BASE_DIR / "prc" / "orthomosaic"
DEM_DIR = BASE_DIR / "prc" / "dem"

OUTPUT_DIR = BASE_DIR / "parcelas_output" / "analise_preditores"
PARCELAS_DIR = OUTPUT_DIR / "distribuicao_preditores"

CRS_METRICO = "EPSG:31983"
TOLERANCIA_SOMA = 0.015
RES_ORTHO_M = 0.03          # 3 cm/pixel
BUFFER_DIST_M = -0.15       # -15 cm de buffer interno
PADDING_EXTERNO_M = 0.25    # 25 cm de margem para o recorte visual

PREDITORES_NOMES = [
    "NDVI", "GNDVI", "NDRE", "RGRI", "NGRDI", "ARI2", "EXG", "DEM_ROUGHNESS"
]

MAPEAMENTO_VOOS = {
    1: {"nome": "Voo 1", "range": range(1, 10),  "ortho": "mirafloresp1-9.tif",   "dem": "mirafloresp1-9_dem.tif"},
    2: {"nome": "Voo 2", "range": range(10, 20), "ortho": "mirafloresp10-19.tif", "dem": "mirafloresp10-19_dem.tif"},
    3: {"nome": "Voo 3", "range": range(20, 35), "ortho": "mirafloresp20-34.tif", "dem": "mirafloresp20-34_dem.tif"},
    4: {"nome": "Voo 4", "range": range(35, 37), "ortho": "mirafloresp35-36.tif", "dem": "mirafloresp35-36_dem.tif"},
    5: {"nome": "Voo 5", "range": range(37, 43), "ortho": "mirafloresp37-42.tif", "dem": "mirafloresp37-42_dem.tif"},
    6: {"nome": "Voo 6", "range": range(43, 51), "ortho": "mirafloresp43-50.tif", "dem": "mirafloresp43-50_dem.tif"},
}

PARCELAS_GRADIENTE_PADRAO = [8, 10, 28, 35, 41, 49]


def setup_environment():
    """Cria as pastas de saída e configura o logger."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PARCELAS_DIR.mkdir(parents=True, exist_ok=True)
    
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_visualizacoes.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente de visualizações inicializado em: %s", OUTPUT_DIR.resolve())


# =============================================================================
# 2. CARREGAMENTO DO SHAPEFILE
# =============================================================================
def carregar_shapefile_robusto(shp_path, crs_target=CRS_METRICO):
    try:
        gdf = gpd.read_file(shp_path)
        gdf.columns = [c.lower() for c in gdf.columns]
        if gdf.crs is None:
            gdf.set_crs("EPSG:4326", inplace=True)
        return gdf.to_crs(crs_target)
    except Exception as e_gpd:
        logging.warning("GeoPandas indisponível (%s). Ativando leitor binário puro...", e_gpd)

    shp_p = Path(shp_path)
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
        for _ in range(n_recs):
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
    trans = pyproj.Transformer.from_crs("EPSG:4326", crs_target, always_xy=True)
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
    return gpd.GeoDataFrame(df_shp, geometry=geoms, crs=crs_target)


# =============================================================================
# 3. RECORTE DE ALTA RESOLUÇÃO E EXTRAÇÃO DOS PREDITORES POR PIXEL
# =============================================================================
def recortar_raster_on_the_fly(src, geom_orig, padding_m=0.25, target_res=0.03):
    """Recorta raster com margem de padding e reamostra para 3 cm em memória."""
    minx, miny, maxx, maxy = geom_orig.bounds
    minx -= padding_m
    miny -= padding_m
    maxx += padding_m
    maxy += padding_m
    
    dst_w = max(1, int(np.round((maxx - minx) / target_res)))
    dst_h = max(1, int(np.round((maxy - miny) / target_res)))
    dst_transform = from_bounds(minx, miny, maxx, maxy, dst_w, dst_h)
    
    src_bounds = transform_bounds(CRS_METRICO, src.crs, minx - 0.5, miny - 0.5, maxx + 0.5, maxy + 0.5)
    window = src.window(*src_bounds).round_offsets().round_shape()
    window = window.intersection(Window(0, 0, src.width, src.height))
    
    if window.width <= 0 or window.height <= 0:
        return None, None, None
        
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
    extent_utm = [minx, maxx, miny, maxy]
    return dst_data, dst_transform, extent_utm


def extrair_pixel_arrays_parcela(id_parcela, num_voo, gdf_parc):
    """
    Recorta ortomosaico e DEM da parcela a 3 cm/px e calcula os preditores
    exclusivamente nos pixels válidos dentro do buffer interno de -15 cm.
    """
    conf = MAPEAMENTO_VOOS[num_voo]
    ortho_path = ORTHO_DIR / conf["ortho"]
    dem_path = DEM_DIR / conf["dem"]
    
    m_idx = gdf_parc.index[gdf_parc["id_parcela"].astype(str).str.extract(r'(\d+)')[0].astype(int) == id_parcela].tolist()
    if not m_idx:
        return None
        
    row_p = gdf_parc.iloc[m_idx[0]]
    geom_orig = row_p.geometry
    geom_buf = geom_orig.buffer(BUFFER_DIST_M)
    
    with rasterio.open(ortho_path) as src_o, rasterio.open(dem_path) as src_d:
        dados_o, dst_trans, extent_utm = recortar_raster_on_the_fly(src_o, geom_orig, PADDING_EXTERNO_M, RES_ORTHO_M)
        dados_d, _, _ = recortar_raster_on_the_fly(src_d, geom_orig, PADDING_EXTERNO_M, RES_ORTHO_M)
        
    if dados_o is None or dados_d is None:
        return None
        
    dst_h, dst_w = dados_o.shape[1], dados_o.shape[2]
    mask_orig = geometry_mask([geom_orig], transform=dst_trans, invert=True, out_shape=(dst_h, dst_w), all_touched=False)
    mask_buf = geometry_mask([geom_buf], transform=dst_trans, invert=True, out_shape=(dst_h, dst_w), all_touched=False)
    
    b1, b2, b3 = dados_o[0], dados_o[1], dados_o[2]
    b4, b5, b6, b7 = dados_o[3], dados_o[4], dados_o[5], dados_o[6]
    dem_raw = dados_d[0]
    
    valid_px = (
        mask_buf & ~np.isnan(b4) & ~np.isnan(b5) & ~np.isnan(b6) & ~np.isnan(b7) &
        (b4 > 0) & (b4 < 65530) & (b5 > 0) & (b5 < 65530) &
        (b6 > 0) & (b6 < 65530) & (b7 > 0) & (b7 < 65530)
    )
    
    # Composição RGB com fundo branco fora da parcela
    rgb = np.ones((dst_h, dst_w, 3), dtype=np.float32)
    pts_rgb = mask_orig & (b1 > 0) & (b1 < 65530) & (b2 > 0) & (b2 < 65530) & (b3 > 0) & (b3 < 65530)
    if np.sum(pts_rgb) > 10:
        p2_r, p98_r = np.percentile(b1[pts_rgb], (2, 98))
        p2_g, p98_g = np.percentile(b2[pts_rgb], (2, 98))
        p2_b, p98_b = np.percentile(b3[pts_rgb], (2, 98))
        rgb[pts_rgb, 0] = np.clip((b1[pts_rgb] - p2_r) / (p98_r - p2_r + 1e-8), 0, 1)
        rgb[pts_rgb, 1] = np.clip((b2[pts_rgb] - p2_g) / (p98_g - p2_g + 1e-8), 0, 1)
        rgb[pts_rgb, 2] = np.clip((b3[pts_rgb] - p2_b) / (p98_b - p2_b + 1e-8), 0, 1)

    # Reflectância calibrada (escala 10.000) nos pixels do buffer
    g_ref = b4[valid_px] / 10000.0
    r_ref = b5[valid_px] / 10000.0
    re_ref = b6[valid_px] / 10000.0
    nir_ref = b7[valid_px] / 10000.0
    
    # 7 Índices Espectrais
    ndvi_px = (nir_ref - r_ref) / (nir_ref + r_ref + 1e-8)
    gndvi_px = (nir_ref - g_ref) / (nir_ref + g_ref + 1e-8)
    ndre_px = (nir_ref - re_ref) / (nir_ref + re_ref + 1e-8)
    rgri_px = r_ref / (g_ref + 1e-8)
    ari2_px = (nir_ref / (g_ref + 1e-8)) - (nir_ref / (re_ref + 1e-8))
    
    rgb_sum = b1[valid_px] + b2[valid_px] + b3[valid_px] + 1e-8
    exg_px = (2.0 * b2[valid_px] - b1[valid_px] - b3[valid_px]) / rgb_sum
    ngrdi_px = (b2[valid_px] - b1[valid_px]) / (b2[valid_px] + b1[valid_px] + 1e-8)
    
    # 8. DEM_ROUGHNESS: Resíduos da superfície após remoção de plano 2D local
    dem_pts = (valid_px) & (dem_raw > -500) & (dem_raw < 5000) & (~np.isnan(dem_raw))
    if np.sum(dem_pts) >= 12:
        rows_d, cols_d = np.where(dem_pts)
        X_d = (cols_d - np.mean(cols_d)) * RES_ORTHO_M
        Y_d = (rows_d - np.mean(rows_d)) * RES_ORTHO_M
        Z_d = dem_raw[rows_d, cols_d] - np.mean(dem_raw[rows_d, cols_d])
        A_d = np.column_stack([X_d, Y_d, np.ones_like(X_d)])
        coeffs_d, _, _, _ = np.linalg.lstsq(A_d, Z_d, rcond=None)
        dem_roughness_px = Z_d - (A_d @ coeffs_d)
    else:
        dem_roughness_px = np.array([0.0])

    dados_preditores_pixel = {
        "NDVI": ndvi_px,
        "GNDVI": gndvi_px,
        "NDRE": ndre_px,
        "RGRI": rgri_px,
        "NGRDI": ngrdi_px,
        "ARI2": ari2_px,
        "EXG": exg_px,
        "DEM_ROUGHNESS": dem_roughness_px
    }
    
    info_parcela = {
        "id_parcela": id_parcela,
        "voo_nome": conf["nome"],
        "p_gord": float(row_p.get("p_gord", 0.0)),
        "p_nat": float(row_p.get("p_nat", 0.0)),
        "p_solo": float(row_p.get("p_solo", 0.0)),
        "p_outros": float(row_p.get("p_outros", 0.0)),
        "rgb": rgb,
        "extent_utm": extent_utm,
        "geom_orig": geom_orig,
        "geom_buf": geom_buf
    }
    return dados_preditores_pixel, info_parcela


# =============================================================================
# 4. FIGURA 1: PAINEL DE SCATTER PLOTS DAS DERIVAÇÕES CAMPEÃS
# =============================================================================
def gerar_figura_scatter_plots(df_valid):
    logging.info("Identificando as variações matemáticas campeãs de cada preditor...")
    
    # Mapeia colunas para cada uma das 8 famílias de preditores
    candidatos_familias = {
        "NDVI": [c for c in df_valid.columns if c.startswith("ndvi_") or c.startswith("frac_ndvi_")],
        "GNDVI": [c for c in df_valid.columns if c.startswith("gndvi_")],
        "NDRE": [c for c in df_valid.columns if c.startswith("ndre_")],
        "RGRI": [c for c in df_valid.columns if c.startswith("rgri_")],
        "NGRDI": [c for c in df_valid.columns if c.startswith("ngrdi_")],
        "ARI2": [c for c in df_valid.columns if c.startswith("ari2_")],
        "EXG": [c for c in df_valid.columns if c.startswith("exg_")],
        "DEM_ROUGHNESS": [c for c in df_valid.columns if "dem_roughness" in c or "dem_amplitude" in c]
    }
    
    campeas = []
    for nome_p in PREDITORES_NOMES:
        cols_fam = candidatos_familias[nome_p]
        corrs = df_valid[cols_fam].apply(lambda s: s.corr(df_valid["p_gord"]))
        best_col = corrs.abs().idxmax()
        best_r = corrs[best_col]
        campeas.append((nome_p, best_col, best_r))
        logging.info("  -> %s: Variação campeã = '%s' (r = %+.4f)", nome_p, best_col, best_r)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), dpi=300, facecolor="white")
    axes = axes.flatten()
    
    y_gord = df_valid["p_gord"].values
    
    for i, (pred_label, col_name, r_val) in enumerate(campeas):
        ax = axes[i]
        x_vals = df_valid[col_name].values
        
        # Pontos das 47 parcelas válidas
        ax.scatter(x_vals, y_gord, color="#2b5c8f", s=40, alpha=0.85, edgecolors="none")
        
        # Reta de tendência linear
        m_poly, b_poly = np.polyfit(x_vals, y_gord, 1)
        x_trend = np.linspace(x_vals.min(), x_vals.max(), 50)
        ax.plot(x_trend, m_poly * x_trend + b_poly, color="#d95f02", linestyle="--", linewidth=1.4)
        
        # Subtítulo com o valor de correlação
        ax.set_title(f"{pred_label} ({col_name})\n(r = {r_val:+.3f})", fontsize=9.5, weight="bold", pad=6)
        ax.set_ylabel("p_gord (0 a 1)", fontsize=8.5)
        ax.set_xlabel(col_name, fontsize=8.5)
        ax.set_ylim(-0.05, 1.05)
        
        ax.grid(False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
            
    fig.suptitle(f"Dispersão dos Preditores de Maior Correlação com p_gord (N = {len(df_valid)})",weight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    
    out_path = OUTPUT_DIR / "top_correlacoes.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logging.info("Figura 1 salva com sucesso em: %s", out_path.name)


# =============================================================================
# 5. FIGURA 2: PAINEL POR PARCELA (RGB + GRADE 3x3 DE BOXPLOT E HISTOGRAMAS)
# =============================================================================
def gerar_painel_visual_parcela(id_parcela, num_voo, gdf_parc):
    res = extrair_pixel_arrays_parcela(id_parcela, num_voo, gdf_parc)
    if res is None:
        return
        
    dados_pred_px, info_p = res
    
    fig = plt.figure(figsize=(19, 11), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(3, 4, figure=fig, width_ratios=[1.25, 1.0, 1.0, 1.0], wspace=0.28, hspace=0.38)
    
    # Composição RGB Real com Linha do Buffer (-15 cm)
    ax_rgb = fig.add_subplot(gs[:, 0])
    ax_rgb.imshow(info_p["rgb"], extent=info_p["extent_utm"], origin="upper", aspect="equal")
    
    # Desenho dos contornos da parcela e do buffer
    x_orig, y_orig = info_p["geom_orig"].exterior.xy
    x_buf, y_buf = info_p["geom_buf"].exterior.xy
    ax_rgb.plot(x_orig, y_orig, color="black", linestyle="--", linewidth=1.1, label="Parcela Original")
    ax_rgb.plot(x_buf, y_buf, color="#e41a1c", linestyle="-", linewidth=2.0, label="Buffer (-15 cm)")
    
    ax_rgb.set_title("Composição RGB Real", weight="bold", pad=10, fontsize=11)
    ax_rgb.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=8)
    ax_rgb.axis("off")
    ax_rgb.grid(False)

    # GRADE 3x3 — SUBPLOT 1: Boxplots Conjuntos dos Preditores
    ax_box = fig.add_subplot(gs[0, 1])
    dados_box = [dados_pred_px[pname] for pname in PREDITORES_NOMES]
    cores_box = ["#1b7837", "#006837", "#78c679", "#d95f02", "#66a61e", "#7570b3", "#e7298a", "#2b5c8f"]
    
    try:
        bp = ax_box.boxplot(dados_box, tick_labels=PREDITORES_NOMES, patch_artist=True, showfliers=False)
    except TypeError:
        bp = ax_box.boxplot(dados_box, labels=PREDITORES_NOMES, patch_artist=True, showfliers=False)
        
    for patch, cor in zip(bp["boxes"], cores_box):
        patch.set_facecolor(cor)
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set(color="black", linewidth=1.4)
        
    ax_box.set_title("Boxplot (8 Preditores)", weight="bold", pad=6, fontsize=9.5)
    ax_box.set_ylabel("Valor do Preditor", fontsize=8.0)
    ax_box.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax_box.tick_params(axis="y", labelsize=8.0)
    ax_box.grid(False)
    for sp in ["top", "right"]:
        ax_box.spines[sp].set_visible(False)

    # GRADE 3x3 — SUBPLOTS 2 A 9: Histogramas dos Preditores
    locs_grid = [
        (0, 2), (0, 3),
        (1, 1), (1, 2), (1, 3),
        (2, 1), (2, 2), (2, 3)
    ]
    
    for idx_pred, (r_pos, c_pos) in enumerate(locs_grid):
        pname = PREDITORES_NOMES[idx_pred]
        arr_vals = dados_pred_px[pname]
        ax_h = fig.add_subplot(gs[r_pos, c_pos])
        
        # Bins de largura fixa
        # bin_width = 0.05
        # min_v = np.floor(np.nanmin(arr_vals) / bin_width) * bin_width
        # max_v = np.ceil(np.nanmax(arr_vals) / bin_width) * bin_width
        # bins = np.arange(min_v, max_v + bin_width, bin_width)
        # if len(bins) < 2:
        #     bins = np.array([min_v, min_v + bin_width])
            
        # counts, edges = np.histogram(arr_vals, bins=bins)
        # freq_rel = (counts / len(arr_vals)) * 100.0  # Escala 0% a 100%
        
        # # Largura da barra com espaçamento sutil
        # largura_barra = bin_width * 0.88
        # ax_h.bar(edges[:-1], freq_rel, width=largura_barra, align="edge",
        #          color=cores_box[idx_pred], alpha=0.72, edgecolor="none")
        
        counts, edges = np.histogram(arr_vals, bins="auto")
        freq_rel = (counts / len(arr_vals)) * 100.0  # Frequência relativa em %
        larguras = np.diff(edges)  # Largura exata de cada barra
        
        ax_h.bar(edges[:-1], freq_rel, width=larguras, align="edge", color=cores_box[idx_pred], alpha=0.72, edgecolor="none")
        
        # Eixo Y dinâmico com 30% de margem no topo para linhas e legendas
        teto_y = max(freq_rel.max() * 1.30, 5.0)
        ax_h.set_ylim(0, teto_y)
        
        ax_h.set_ylabel("% Pixels", fontsize=7.5)
        ax_h.tick_params(labelsize=7.5)
        ax_h.grid(False)
        for sp in ["top", "right"]:
            ax_h.spines[sp].set_visible(False)
            
        # Linhas de referência: Média, Mediana e Quartis Q1 e Q3
        v_mean = float(np.mean(arr_vals))
        v_med = float(np.median(arr_vals))
        v_q1, v_q3 = np.percentile(arr_vals, [25, 75])
        v_p10, v_p90 = np.percentile(arr_vals, [10, 90])
        
        ax_h.axvline(v_mean, color="#d95f02", linestyle="-", linewidth=1.3, label=f"Média: {v_mean:.2f}")
        ax_h.axvline(v_med, color="black", linestyle="--", linewidth=1.3, label=f"Mediana: {v_med:.2f}")
        ax_h.axvline(v_p10, color="gray", linestyle="-.", linewidth=1.1, label=f"P10/P90" if idx_pred == 0 else "")
        ax_h.axvline(v_p90, color="gray", linestyle="-.", linewidth=1.1)
        ax_h.axvline(v_q1, color="#7570b3", linestyle=":", linewidth=1.1, label="Q1/Q3" if idx_pred == 0 else "")
        ax_h.axvline(v_q3, color="#7570b3", linestyle=":", linewidth=1.1)
        
        # Parâmetros estatísticos no título do histograma
        v_std = float(np.std(arr_vals))
        v_iqr = float(v_q3 - v_q1)
        v_skew = float(skew(arr_vals))
        v_rcvq = float(v_iqr / (abs(v_med) + 1e-8))
        
        ax_h.set_title(
            f"{pname}\nσ={v_std:.3f} | Skew={v_skew:.2f} | RCVQ={v_rcvq:.2f}\nP10={v_p10:.2f} | P90={v_p90:.2f} | IQR={v_iqr:.3f}",
            fontsize=8.0, weight="bold", pad=4
        )
        ax_h.legend(frameon=False, fontsize=7.0)
                        

    fig.suptitle(
        f"Parcela P{id_parcela} ({info_p['voo_nome']}) — "
        f"Capim-Gordura: {info_p['p_gord']*100:.1f}% | "
        f"Nativas: {info_p['p_nat']*100:.1f}% | "
        f"Solo Exposto: {info_p['p_solo']*100:.1f}% | "
        f"Outros: {info_p['p_outros']*100:.1f}%",
        weight="bold", fontsize=12.5, y=0.99
    )
    
    out_file = PARCELAS_DIR / f"parcela_P{id_parcela}_{info_p['voo_nome'].lower().replace(' ', '_')}_distribuicao_preditores.png"
    fig.savefig(out_file, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logging.info("Painel da Parcela P%d salvo com sucesso: %s", id_parcela, out_file.name)


# =============================================================================
# 6. FLUXO PRINCIPAL
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Geração de Visualizações Analíticas e Painéis de Debug por Parcela")
    parser.add_argument("--todas", action="store_true", help="Gera o painel individual para todas as 47 parcelas válidas.")
    parser.add_argument("--parcelas", type=int, nargs="+", default=None, help="Lista explícita de IDs de parcelas para plotar (ex: --parcelas 8 10 28).")
    args = parser.parse_args()
    
    setup_environment()
    
    # 1. Carrega dataset curado e isola as parcelas válidas
    df = pd.read_csv(DATASET_PATH)
    df["soma_proporcoes"] = df[["p_gord", "p_nat", "p_solo", "p_outros"]].sum(axis=1)
    df_valid = df[(df["soma_proporcoes"] - 1.0).abs() <= TOLERANCIA_SOMA].copy().reset_index(drop=True)
    logging.info("Dataset carregado: %d parcelas íntegras aprovadas.", len(df_valid))
    
    # 2. Carrega geometrias do shapefile
    gdf_parc = carregar_shapefile_robusto(SHP_PATH, crs_target=CRS_METRICO)
    
    # 3. Executa a Figura de 8 scatter plots
    gerar_figura_scatter_plots(df_valid)
    
    # 4. Executa Painéis individuais por parcela
    if args.todas:
        parcelas_alvo = df_valid["id_parcela"].tolist()
    elif args.parcelas is not None:
        parcelas_alvo = args.parcelas
    else:
        # Padrão: 6 parcelas representativas do gradiente ecológico (1 por voo)
        parcelas_alvo = PARCELAS_GRADIENTE_PADRAO
        
    logging.info("Gerando painéis individuais para as seguintes parcelas: %s", parcelas_alvo)
    
    for id_p in parcelas_alvo:
        voo_pertence = None
        for v_num, conf in MAPEAMENTO_VOOS.items():
            if id_p in conf["range"]:
                voo_pertence = v_num
                break
        if voo_pertence is not None:
            gerar_painel_visual_parcela(id_p, voo_pertence, gdf_parc)
        else:
            logging.warning("Voo da parcela P%d não identificado!", id_p)
            
    logging.info("Processamento finalizado! Verifique os produtos em: '%s'.", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()