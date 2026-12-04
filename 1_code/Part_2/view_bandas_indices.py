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
import pyproj
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

# Configuração estética
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "figure.titlesize": 13.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

# =============================================================================
# 1. CONFIGURAÇÕES
# =============================================================================
BASE_DIR = Path(".")
ORTHO_DIR = BASE_DIR / "prc" / "orthomosaic"
DEM_DIR = BASE_DIR / "prc" / "dem"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
DATASET_PATH = BASE_DIR / "extracao_features_output" / "dataset_modelagem_curado.csv"
OUTPUT_DIR = BASE_DIR / "parcelas_output" / "visual_bandas_indices"

CRS_METRICO = "EPSG:31983" 
RES_ORTHO_M = 0.03          # 3.0 cm/pixel nativo
BUFFER_DIST_M = -0.15       # -15 cm de buffer interno
PADDING_EXTERNO_M = 0.25  

# Mapeamento oficial dos voos e arquivos
MAPEAMENTO_VOOS = {
    1: {"nome": "Voo 1", "range": range(1, 10),  "ortho": "mirafloresp1-9.tif"},
    2: {"nome": "Voo 2", "range": range(10, 20), "ortho": "mirafloresp10-19.tif"},
    3: {"nome": "Voo 3", "range": range(20, 35), "ortho": "mirafloresp20-34.tif"},
    4: {"nome": "Voo 4", "range": range(35, 37), "ortho": "mirafloresp35-36.tif"},
    5: {"nome": "Voo 5", "range": range(37, 43), "ortho": "mirafloresp37-42.tif"},
    6: {"nome": "Voo 6", "range": range(43, 51), "ortho": "mirafloresp43-50.tif"},
}

# Parcelas representativas, uma por voo
PARCELAS_GRADIENTE_PADRAO = {
    1: 8,
    2: 10,
    3: 28,
    4: 35,
    5: 41,
    6: 49
}


def setup_environment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_debug_parcelas_bandas_indices.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Diretório de saída inicializado em: %s", OUTPUT_DIR.resolve())


# =============================================================================
# 2. CARREGAMENTO DO SHAPEFILE
# =============================================================================
def carregar_shapefile(shp_path, crs_target=CRS_METRICO):
    try:
        gdf = gpd.read_file(shp_path)
        gdf.columns = [c.lower() for c in gdf.columns]
        if gdf.crs is None:
            gdf.set_crs("EPSG:4326", inplace=True)
        return gdf.to_crs(crs_target)
    except Exception as e_gpd:
        logging.warning("GeoPandas/GDAL indisponível (%s). Usando leitor binário puro...", e_gpd)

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
            f_name = f[:11].split(b'\x00')[0].decode("latin1", errors="ignore").strip().lower()
            fields.append((f_name, f[16]))
            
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

    # Leitura dos polígonos no .shp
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
    gdf = gpd.GeoDataFrame(df_shp, geometry=geoms, crs=crs_target)
    return gdf


# =============================================================================
# 3. RECORTE DE ALTA RESOLUÇÃO (3 cm/px)
# =============================================================================
def recortar_janela_parcela(src, geom_orig, padding_m=0.25, target_res=0.03):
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
    src_transform = src.window_transform(window)
    
    dst_data = np.zeros((src.count, dst_h, dst_w), dtype=np.float32)
    nodata_val = src.nodata if src.nodata is not None else 65535
    
    reproject(
        source=src_data,
        destination=dst_data,
        src_transform=src_transform,
        src_crs=src.crs,
        dst_transform=dst_transform,
        dst_crs=CRS_METRICO,
        resampling=Resampling.bilinear,
        src_nodata=nodata_val,
        dst_nodata=np.nan
    )
    
    extent_utm = [minx, maxx, miny, maxy]
    return dst_data, dst_transform, extent_utm


# =============================================================================
# 4. COMPOSIÇÃO RGB 
# =============================================================================
def gerar_rgb(b1, b2, b3, mask_parcela):
    h, w = b1.shape
    rgb = np.ones((h, w, 3), dtype=np.float32)  # Inicializa tudo como branco puro
    
    pixels_amostragem = mask_parcela & (b1 > 0) & (b1 < 65530) & (b2 > 0) & (b2 < 65530) & (b3 > 0) & (b3 < 65530)
    
    if np.sum(pixels_amostragem) > 10:
        p2_r, p98_r = np.percentile(b1[pixels_amostragem], (2, 98))
        p2_g, p98_g = np.percentile(b2[pixels_amostragem], (2, 98))
        p2_b, p98_b = np.percentile(b3[pixels_amostragem], (2, 98))
        
        r_norm = np.clip((b1 - p2_r) / (p98_r - p2_r + 1e-8), 0.0, 1.0)
        g_norm = np.clip((b2 - p2_g) / (p98_g - p2_g + 1e-8), 0.0, 1.0)
        b_norm = np.clip((b3 - p2_b) / (p98_b - p2_b + 1e-8), 0.0, 1.0)
        
        rgb[pixels_amostragem, 0] = r_norm[pixels_amostragem]
        rgb[pixels_amostragem, 1] = g_norm[pixels_amostragem]
        rgb[pixels_amostragem, 2] = b_norm[pixels_amostragem]
        
    return rgb


# =============================================================================
# 5. GERADOR DO PAINEL
# =============================================================================
def plotar_painel_debug_parcela(id_parcela, num_voo, gdf_parc):
    config = MAPEAMENTO_VOOS[num_voo]
    ortho_path = ORTHO_DIR / config["ortho"]
    
    if not ortho_path.exists():
        logging.warning("Ortomosaico do %s não encontrado em %s.", config["nome"], ortho_path)
        return
        
    # Localiza a parcela no GeoDataFrame
    m_idx = gdf_parc.index[gdf_parc["id_parcela"].astype(str).str.extract(r'(\d+)')[0].astype(int) == id_parcela].tolist()
    if not m_idx:
        logging.warning("Parcela P%d não localizada no shapefile!", id_parcela)
        return
        
    row_p = gdf_parc.iloc[m_idx[0]]
    geom_orig = row_p.geometry
    geom_buf = geom_orig.buffer(BUFFER_DIST_M)
    
    area_orig = float(geom_orig.area)
    area_buf = float(geom_buf.area)
    
    p_gord = float(row_p.get("p_gord", 0.0))
    p_nat = float(row_p.get("p_nat", 0.0))
    p_solo = float(row_p.get("p_solo", 0.0))
    
    logging.info("Processando Parcela P%d (%s) — Invasão: %.1f%%...", id_parcela, config["nome"], p_gord * 100)
    
    with rasterio.open(ortho_path) as src_o:
        dados_crop, dst_transform, extent_utm = recortar_janela_parcela(
            src_o, geom_orig, padding_m=PADDING_EXTERNO_M, target_res=RES_ORTHO_M
        )
        
    if dados_crop is None:
        logging.error("Falha ao recortar dados da Parcela P%d!", id_parcela)
        return
        
    dst_h, dst_w = dados_crop.shape[1], dados_crop.shape[2]
    
    # Máscaras vetoriais
    mask_orig = geometry_mask([geom_orig], transform=dst_transform, invert=True, out_shape=(dst_h, dst_w), all_touched=False)
    mask_buf = geometry_mask([geom_buf], transform=dst_transform, invert=True, out_shape=(dst_h, dst_w), all_touched=False)
    
    b1 = dados_crop[0]  # RGB-Red
    b2 = dados_crop[1]  # RGB-Green
    b3 = dados_crop[2]  # RGB-Blue
    b4 = dados_crop[3]  # MS-Green
    b5 = dados_crop[4]  # MS-Red
    b6 = dados_crop[5]  # MS-RedEdge
    b7 = dados_crop[6]  # MS-NIR
    
    # Validação de pixels do sensor dentro do buffer
    valid_px = (
        mask_buf & ~np.isnan(b4) & ~np.isnan(b5) & ~np.isnan(b6) & ~np.isnan(b7) &
        (b4 > 0) & (b4 < 65530) & (b5 > 0) & (b5 < 65530) &
        (b6 > 0) & (b6 < 65530) & (b7 > 0) & (b7 < 65530)
    )
    n_valid = int(np.sum(valid_px))
    
    # Bandas multiespectrais em reflectância (escala 10.000)
    g_ref = np.where(valid_px, b4 / 10000.0, np.nan)
    r_ref = np.where(valid_px, b5 / 10000.0, np.nan)
    re_ref = np.where(valid_px, b6 / 10000.0, np.nan)
    nir_ref = np.where(valid_px, b7 / 10000.0, np.nan)
    
    # Índices Espectrais
    ndvi = np.where(valid_px, (nir_ref - r_ref) / (nir_ref + r_ref + 1e-8), np.nan)
    ndre = np.where(valid_px, (nir_ref - re_ref) / (nir_ref + re_ref + 1e-8), np.nan)
    gndvi = np.where(valid_px, (nir_ref - g_ref) / (nir_ref + g_ref + 1e-8), np.nan)
    rgri = np.where(valid_px, r_ref / (g_ref + 1e-8), np.nan)
    ari2 = np.where(valid_px, (nir_ref / (g_ref + 1e-8)) - (nir_ref / (re_ref + 1e-8)), np.nan)
    
    rgb_sum = b1 + b2 + b3 + 1e-8
    exg = np.where(valid_px, (2.0 * b2 - b1 - b3) / rgb_sum, np.nan)
    ngrdi = np.where(valid_px, (b2 - b1) / (b2 + b1 + 1e-8), np.nan)
    
    rgb_display = gerar_rgb(b1, b2, b3, mask_orig)
    
    # Coordenadas dos contornos
    x_orig, y_orig = geom_orig.exterior.xy
    x_buf, y_buf = geom_buf.exterior.xy
    
    # RENDERIZAÇÃO DA FIGURA
    fig, axes = plt.subplots(3, 4, figsize=(18, 13.5), dpi=300, facecolor="white")
    axes = axes.flatten()
    
    dados_mapas = [
        (g_ref,   "Banda MS-Green (Reflectância)",     "YlGn",    0.0, 0.40),
        (r_ref,   "Banda MS-Red (Reflectância)",       "YlOrRd",  0.0, 0.40),
        (re_ref,  "Banda MS-RedEdge (Reflectância)",   "Oranges", 0.0, 0.55),
        (nir_ref, "Banda MS-NIR (Reflectância)",       "viridis", 0.0, 0.70),
        (ndvi,    "NDVI (NIR - Red)",                  "RdYlGn",  0.15, 0.65),
        (ndre,    "NDRE (NIR - RedEdge)",              "RdYlGn",  0.05, 0.35),
        (gndvi,   "GNDVI (NIR - Green)",               "RdYlGn",  0.30, 0.70),
        (rgri,    "RGRI (Red / Green)",                "YlOrRd",  0.90, 1.60),
        (ari2,    "ARI2 (Índice de Antocianina)",      "plasma",  1.0, 3.0),
        (exg,     "EXG (Excess Green)",                "PiYG",   -0.05, 0.06),
        (ngrdi,   "NGRDI (Green - Red)",               "RdYlGn", -0.10, 0.02)
    ]
    
    # Subplot 1: Imagem RGB Real + Delimitação do Buffer
    ax0 = axes[0]
    ax0.imshow(rgb_display, extent=extent_utm, origin="upper", aspect="equal")
    ax0.plot(x_orig, y_orig, color="black", linestyle="--", linewidth=1.1, label="Contorno Parcela")
    ax0.plot(x_buf, y_buf, color="#e41a1c", linestyle="-", linewidth=2.0, label="Área Buffer (-15 cm)")
    
    ax0.set_title(
        f"1. Mosaico RGB Real (3 cm/px)\n"
        f"Área Real: {area_orig:.2f} m² | Buffer: {area_buf:.2f} m²\nPixels Válidos: {n_valid}",
        weight="bold", pad=8
    )
    ax0.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=8)
    
    ax0.axis("off")
    div0 = make_axes_locatable(ax0)
    cax0 = div0.append_axes("bottom", size="4.5%", pad=0.08)
    cax0.axis("off") 
    
    # Subplots 2 a 12: Bandas e Índices por Pixel
    for i, (arr_val, titulo_sub, nome_cmap, vm, vx) in enumerate(dados_mapas, start=1):
        ax = axes[i]
        
        cmap = plt.get_cmap(nome_cmap).copy()
        cmap.set_bad(color="white")
        
        # Ajuste dinâmico robusto se os limites ficarem fora da escala padrão
        vals_validos = arr_val[~np.isnan(arr_val)]
        if len(vals_validos) > 5:
            p1_v, p99_v = np.percentile(vals_validos, (1, 99))
            vmin_real = min(vm, p1_v) if vm is not None else p1_v
            vmax_real = max(vx, p99_v) if vx is not None else p99_v
        else:
            vmin_real, vmax_real = vm, vx
            
        # im = ax.imshow(arr_val, extent=extent_utm, origin="upper", cmap=cmap, vmin=vmin_real, vmax=vmax_real, aspect="equal")
        im = ax.imshow(arr_val, extent=extent_utm, origin="upper", cmap=cmap, vmin=p1_v, vmax=p99_v, aspect="equal")
        
        # Desenha a linha sutil do contorno do buffer para visualização da geometria
        ax.plot(x_buf, y_buf, color="#333333", linestyle=":", linewidth=0.8, alpha=0.7)
        
        num_ordem = i + 1
        ax.set_title(f"{num_ordem}. {titulo_sub}", weight="bold", pad=8)
        ax.axis("off")
        
        # Barra de cor horizontal 
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="4.5%", pad=0.08)
        cb = plt.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8)
        
    fig.suptitle(
        f"Diagnóstico Espectral por Pixel (3 cm/px) — Parcela P{id_parcela} ({config['nome']})\n"
        f"Cobertura Observada em Campo: Capim-Gordura = {p_gord*100:.1f}% | Nativas = {p_nat*100:.1f}% | Solo Exposto = {p_solo*100:.1f}%",
        weight="bold", y=0.99
    )
    
    out_file = OUTPUT_DIR / f"parcela_P{id_parcela}_{config['nome'].lower().replace(' ', '_')}_bandas_indices.png"
    fig.savefig(out_file, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logging.info("Painel salvo com sucesso: %s", out_file.name)


# =============================================================================
# 6. FLUXO DE EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Painel de Debug Espectral por Pixel das Parcelas (12 Subplots)")
    parser.add_argument("--parcelas", type=int, nargs="+", default=None, help="Lista explícita de IDs de parcelas para plotar (ex: --parcelas 8 10 28). Se omitido, usa a seleção padrão de 1 por voo.")
    parser.add_argument("--voo", type=int, choices=[1, 2, 3, 4, 5, 6], default=None, help="Gera o debug apenas para a parcela representativa do voo indicado (1 a 6).")
    parser.add_argument("--todas_parcelas", action="store_true", help="Gera o debug para todas as parcelas.")
    args = parser.parse_args()
    
    print("""
=======================================================================
  PAINEL DE DEBUG POR PIXEL DAS PARCELAS DE CAMPO (3 cm/px)
=======================================================================
    """)
    setup_environment()
    
    gdf_parc = carregar_shapefile(SHP_PATH, crs_target=CRS_METRICO)
    logging.info("Shapefile de parcelas carregado com %d feições.", len(gdf_parc))
    
    if args.todas_parcelas:
        parcelas_para_rodar = [(int(row["id_parcela"]), v_n) for v_n, conf in MAPEAMENTO_VOOS.items() for idx, row in gdf_parc.iterrows() if int(row["id_parcela"]) in conf["range"]]
    else:
        # Determina quais parcelas e voos executar
        if args.parcelas is not None:
            parcelas_para_rodar = []
            for p_id in args.parcelas:
                # Identifica o voo a partir do número da parcela
                voo_pertence = None
                for v_n, conf in MAPEAMENTO_VOOS.items():
                    if p_id in conf["range"]:
                        voo_pertence = v_n
                        break
                if voo_pertence is not None:
                    parcelas_para_rodar.append((p_id, voo_pertence))
                else:
                    logging.warning("Voo da parcela P%d não identificado!", p_id)
        elif args.voo is not None:
            p_id = PARCELAS_GRADIENTE_PADRAO[args.voo]
            parcelas_para_rodar = [(p_id, args.voo)]
        else:
            # Padrão: 1 parcela por voo cobrindo o gradiente ecológico
            parcelas_para_rodar = [(p_id, v_n) for v_n, p_id in PARCELAS_GRADIENTE_PADRAO.items()]
    
    logging.info("Total de parcelas selecionadas: %d", len(parcelas_para_rodar))
    logging.info("Parcelas selecionadas: %s", parcelas_para_rodar)
    
    for id_p, v_num in parcelas_para_rodar:
        plotar_painel_debug_parcela(id_p, v_num, gdf_parc)
        
    logging.info("Processamento finalizado com sucesso! Figuras disponíveis em: '%s'.", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()