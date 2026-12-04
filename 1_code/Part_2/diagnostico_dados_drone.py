"""
===============================================================================
DIAGNÓSTICO E CURADORIA DE DADOS MULTIESPECTRAIS E PARCELAS DE CAMPO
===============================================================================
"""

import math
import sys
import glob
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely.geometry
import pyproj
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    print("ERRO: 'rasterio' não está instalado. Instale via: pip install rasterio")
    sys.exit(1)

# Configuração de estilo dos gráficos
sns.set_theme(style="white", palette="muted")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 13,
    "figure.autolayout": True
})

# =============================================================================
# 1. CONFIGURAÇÕES GERAIS E MAPEAMENTO DOS DADOS
# =============================================================================
BASE_DIR = Path(".")
ORTHO_DIR = BASE_DIR / "prc" / "orthomosaic"
DEM_DIR = BASE_DIR / "prc" / "dem"
SHP_PATH = BASE_DIR / "shp" / "P1-50.shp"
OUTPUT_DIR = BASE_DIR / "diagnostico_dados_drone_output"
FIGURES_DIR = OUTPUT_DIR / "figuras"

# Nomes mapeados para sensores de 7 bandas (DJI M3M: 3 RGB + 4 Multiespectral)
BAND_NAMES_7 = [
    "B1 (RGB-R)",
    "B2 (RGB-G)",
    "B3 (RGB-B)",
    "B4 (MS-Green)",
    "B5 (MS-Red)",
    "B6 (MS-RedEdge)",
    "B7 (MS-NIR)"
]
BAND_NAMES_5 = ["Blue", "Green", "Red", "Red Edge", "NIR"]


def setup_environment():
    """Cria os diretórios de saída e configura o logger."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Limpa handlers anteriores para evitar duplicações
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
        
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(OUTPUT_DIR / "execucao_diagnostico.log", mode="w", encoding="utf-8")
        ]
    )
    logging.info("Ambiente de saída inicializado em: %s", OUTPUT_DIR.resolve())


def calcular_gsd_cm(bounds, width, height, crs_str):
    """
    Calcula a resolução espacial em centímetros, mesmo que o CRS seja geográfico.
    """
    min_x, min_y, max_x, max_y = bounds.left, bounds.bottom, bounds.right, bounds.top
    if "4326" in str(crs_str) or "WGS 84" in str(crs_str) or "geographic" in str(crs_str).lower():
        geod = pyproj.Geod(ellps="WGS84")
        _, _, dist_x_m = geod.inv(min_x, min_y, max_x, min_y)
        _, _, dist_y_m = geod.inv(min_x, min_y, min_x, max_y)
        gsd_x_cm = (dist_x_m / width) * 100.0
        gsd_y_cm = (dist_y_m / height) * 100.0
    else:
        # Se for métrico (ex: UTM)
        gsd_x_cm = (abs(max_x - min_x) / width) * 100.0
        gsd_y_cm = (abs(max_y - min_y) / height) * 100.0
    return round(gsd_x_cm, 2), round(gsd_y_cm, 2)


# =============================================================================
# 2. AUDITORIA DOS RASTERS (ORTOMOSAICOS E DEMs)
# =============================================================================
def auditar_rasters():
    """
    Inspeciona os arquivos TIF em prc/orthomosaic e prc/dem.
    Caso metadados_rasters.csv já exista, carrega instantaneamente.
    """
    logging.info("Iniciando auditoria de Rasters (Ortomosaicos e DEMs)...")
    csv_out = OUTPUT_DIR / "metadados_rasters.csv"
    
    ortho_files = sorted(glob.glob(str(ORTHO_DIR / "*.tif*")))
    dem_files = sorted(glob.glob(str(DEM_DIR / "*.tif*")))
    
    logging.info("Ortomosaicos encontrados: %d", len(ortho_files))
    logging.info("DEMs encontrados: %d", len(dem_files))

    registros = []
    amostras_espectrais = {}
    crs_detectado = None

    for idx, fpath in enumerate(ortho_files):
        nome_arquivo = Path(fpath).name
        nome_voo = f"Voo {idx + 1}"
        
        with rasterio.open(fpath) as src:
            crs_str = src.crs.to_string() if src.crs else "EPSG:4326"
            crs_detectado = crs_str
            bounds = src.bounds
            geom_footprint = shapely.geometry.box(bounds.left, bounds.bottom, bounds.right, bounds.top)
            gsd_x, gsd_y = calcular_gsd_cm(bounds, src.width, src.height, crs_str)
            
            # Escolhe nomes das bandas de acordo com o total de canais
            band_names = BAND_NAMES_7 if src.count == 7 else (BAND_NAMES_5 if src.count == 5 else [f"Banda {b+1}" for b in range(src.count)])
            
            # Amostragem por janelas espaciais (evita leitura de gigabytes inteiros)
            n_win = 10
            win_size = 120
            xs = np.linspace(src.width * 0.15, src.width * 0.85 - win_size, n_win, dtype=int)
            ys = np.linspace(src.height * 0.15, src.height * 0.85 - win_size, n_win, dtype=int)
            
            sampled_pixels = {b_name: [] for b_name in band_names}
            for xi, yi in zip(xs, ys):
                win = Window(xi, yi, win_size, win_size)
                arr = src.read(window=win)  # formato: (bandas, win_h, win_w)
                for b_i in range(src.count):
                    b_name = band_names[b_i]
                    vals = arr[b_i].flatten()
                    if src.nodata is not None:
                        vals = vals[vals != src.nodata]
                    vals = vals[(vals > 0) & (vals < 65535)]  # descarta saturação e fundo preto
                    if len(vals) > 0:
                        sampled_pixels[b_name].extend(vals[:500])
                        
            stats_bandas = []
            amostras_voo = {}
            for b_name in band_names:
                vals = np.array(sampled_pixels[b_name])
                if len(vals) > 0:
                    p2, med, p98 = np.percentile(vals, 2), np.median(vals), np.percentile(vals, 98)
                    stats_bandas.append(f"{b_name}: [{p2:.1f}, {med:.1f}, {p98:.1f}]")
                    amostras_voo[b_name] = vals
                else:
                    stats_bandas.append(f"{b_name}: [Sem dados]")
                    
            amostras_espectrais[nome_voo] = amostras_voo

            registros.append({
                "categoria": "Ortomosaico",
                "voo": nome_voo,
                "arquivo": nome_arquivo,
                "n_bandas": src.count,
                "dtype": str(src.dtypes[0]),
                "crs": crs_str,
                "gsd_x_cm": gsd_x,
                "gsd_y_cm": gsd_y,
                "largura_px": src.width,
                "altura_px": src.height,
                "nodata": src.nodata,
                "min_x": bounds.left,
                "min_y": bounds.bottom,
                "max_x": bounds.right,
                "max_y": bounds.top,
                "resumo_reflectancia_p02_p50_p98": "; ".join(stats_bandas),
                "geometry": geom_footprint
            })

    # Processa DEMs
    for idx, fpath in enumerate(dem_files):
        nome_arquivo = Path(fpath).name
        nome_voo = f"Voo {idx + 1}"
        
        with rasterio.open(fpath) as src:
            crs_str = src.crs.to_string() if src.crs else "EPSG:4326"
            bounds = src.bounds
            geom_footprint = shapely.geometry.box(bounds.left, bounds.bottom, bounds.right, bounds.top)
            gsd_x, gsd_y = calcular_gsd_cm(bounds, src.width, src.height, crs_str)
            
            win = Window(src.width // 4, src.height // 4, min(src.width // 2, 500), min(src.height // 2, 500))
            dem_arr = src.read(1, window=win).astype(float)
            if src.nodata is not None:
                dem_arr = dem_arr[dem_arr != src.nodata]
            dem_arr = dem_arr[(dem_arr > -500) & (dem_arr < 5000)]
            
            elev_min = np.nanmin(dem_arr) if len(dem_arr) > 0 else np.nan
            elev_max = np.nanmax(dem_arr) if len(dem_arr) > 0 else np.nan
            elev_med = np.nanmedian(dem_arr) if len(dem_arr) > 0 else np.nan

            registros.append({
                "categoria": "DEM",
                "voo": nome_voo,
                "arquivo": nome_arquivo,
                "n_bandas": src.count,
                "dtype": str(src.dtypes[0]),
                "crs": crs_str,
                "gsd_x_cm": gsd_x,
                "gsd_y_cm": gsd_y,
                "largura_px": src.width,
                "altura_px": src.height,
                "nodata": src.nodata,
                "min_x": bounds.left,
                "min_y": bounds.bottom,
                "max_x": bounds.right,
                "max_y": bounds.top,
                "resumo_reflectancia_p02_p50_p98": f"Elev: [{elev_min:.1f}m a {elev_max:.1f}m, med={elev_med:.1f}m]",
                "geometry": geom_footprint
            })

    df_rasters = pd.DataFrame(registros)
    gdf_rasters = gpd.GeoDataFrame(df_rasters, geometry="geometry", crs=crs_detectado or "EPSG:4326")
    
    # Salva CSV atualizado com as resolucões calculadas em centímetros
    df_rasters.drop(columns=["geometry"]).to_csv(csv_out, index=False, encoding="utf-8")
    logging.info("Metadados dos rasters salvos com sucesso em: %s", csv_out)
    
    return gdf_rasters, amostras_espectrais


# =============================================================================
# 3. AUDITORIA DO SHAPEFILE DAS PARCELAS
# =============================================================================
def auditar_parcelas(gdf_rasters):
    logging.info("Iniciando auditoria do Shapefile de parcelas: %s", SHP_PATH)
    
    if not SHP_PATH.exists():
        logging.error("Shapefile não encontrado em %s!", SHP_PATH)
        return None, None
        
    gdf_parc = gpd.read_file(SHP_PATH)
    logging.info("Número de feições carregadas: %d", len(gdf_parc))
    
    gdf_parc.columns = [c.lower() for c in gdf_parc.columns]
    cols_esperadas = ["id_parcela", "p_gord", "p_nat", "p_solo", "p_outros"]
    cols_faltantes = [c for c in cols_esperadas if c not in gdf_parc.columns]
    if cols_faltantes:
        logging.warning("Colunas ausentes no shapefile: %s", cols_faltantes)
        
    # Garante CRS nas parcelas
    if gdf_parc.crs is None:
        logging.warning("Shapefile sem CRS definido! Assumindo EPSG:4326.")
        gdf_parc.set_crs("EPSG:4326", inplace=True)
        
    # Cálculo de área em m² reprojetado para UTM (EPSG:31983)
    gdf_utm = gdf_parc.to_crs(epsg=31983)
    gdf_parc["area_m2"] = round(gdf_utm.geometry.area, 2)
    
    # Conferência da soma das porcentagens
    cols_pct = [c for c in ["p_gord", "p_nat", "p_solo", "p_outros"] if c in gdf_parc.columns]
    gdf_parc["soma_proporcoes"] = gdf_parc[cols_pct].sum(axis=1)
    gdf_parc["delta_soma_100"] = (gdf_parc["soma_proporcoes"] - 1.0).abs()
    gdf_parc["status_soma"] = np.where(gdf_parc["delta_soma_100"] < 0.015, "OK", "DIVERGENTE") # tolerância de 1,5%
    
    # Cruzamento espacial com as pegadas dos ortomosaicos
    gdf_ortho = gdf_rasters[gdf_rasters["categoria"] == "Ortomosaico"].copy()
    
    # Alinhamento de CRS
    if gdf_ortho.crs != gdf_parc.crs:
        gdf_ortho_aligned = gdf_ortho.to_crs(gdf_parc.crs)
    else:
        gdf_ortho_aligned = gdf_ortho

    voo_detectado_list = []
    sobreposicao_multivoos_list = []
    
    for idx, row in gdf_parc.iterrows():
        voos_contem = []
        for _, r_ortho in gdf_ortho_aligned.iterrows():
            if r_ortho["geometry"].intersects(row.geometry):
                voos_contem.append(r_ortho["voo"])
                
        voo_principal = voos_contem[0] if voos_contem else "Fora dos Voos"
        voo_detectado_list.append(voo_principal)
        sobreposicao_multivoos_list.append("; ".join(voos_contem) if len(voos_contem) > 1 else "Unico")

    gdf_parc["voo_espacial"] = voo_detectado_list
    gdf_parc["status_sobreposicao"] = sobreposicao_multivoos_list
    
    # Exporta auditoria das parcelas
    auditoria_csv = OUTPUT_DIR / "auditoria_parcelas.csv"
    df_parc_save = gdf_parc.drop(columns=["geometry"])
    df_parc_save.to_csv(auditoria_csv, index=False, encoding="utf-8")
    logging.info("Auditoria de parcelas salva em: %s", auditoria_csv)
    
    estatisticas_resumo = df_parc_save[cols_pct + ["area_m2"]].describe().T
    estatisticas_resumo.to_csv(OUTPUT_DIR / "estatisticas_resumo_atributos.csv", encoding="utf-8")
    
    return gdf_parc, estatisticas_resumo


# =============================================================================
# 4. GERAÇÃO DE VISUALIZAÇÕES E DIAGNÓSTICO VISUAL
# =============================================================================
def gerar_visualizacoes(gdf_rasters, gdf_parc, amostras_espectrais):
    logging.info("Gerando figuras de diagnóstico em %s...", FIGURES_DIR)
    
    # Figura 1: Mapa dos Voos vs. Parcelas
    fig, ax = plt.subplots(figsize=(10, 9), dpi=300)
    gdf_ortho = gdf_rasters[gdf_rasters["categoria"] == "Ortomosaico"].to_crs(gdf_parc.crs)
    gdf_ortho.boundary.plot(ax=ax, color="#1f77b4", linewidth=1.5, linestyle="--", label="Pegada Ortomosaico")
    
    for idx, row in gdf_ortho.iterrows():
        minx, miny, maxx, maxy = row.geometry.bounds
        ax.text(minx, maxy, f" {row['voo']}", color="#1f77b4", weight="bold", fontsize=9, va="bottom")
        
    gdf_parc.plot(ax=ax, column="p_gord", cmap="YlOrRd", legend=True,
                  legend_kwds={'label': "Proporção de Capim-Gordura (p_gord)", 'orientation': "horizontal", 'shrink': 0.7},
                  edgecolor="black", linewidth=0.8, zorder=5)
    
    for idx, row in gdf_parc.iterrows():
        id_str = str(row.get("id_parcela", idx+1)).replace("P", "").replace("p", "")
        centroid = row.geometry.centroid
        ax.annotate(id_str, (centroid.x, centroid.y), fontsize=7, color="#111111",
                    ha="center", va="center", weight="bold", zorder=6)

    ax.set_title("Chapada dos Veadeiros: Distribuição Espacial das 50 Parcelas e Cobertura de Voos", pad=12)
    ax.set_xlabel("Longitude / Coordenada X")
    ax.set_ylabel("Latitude / Coordenada Y")
    fig.savefig(FIGURES_DIR / "mapa_cobertura_voos_parcelas.png", bbox_inches="tight")
    plt.close(fig)

    # Figura 2: Boxplots das Classes de Cobertura
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    cols_pct = [c for c in ["p_gord", "p_nat", "p_solo", "p_outros"] if c in gdf_parc.columns]
    df_long = gdf_parc.melt(value_vars=cols_pct, var_name="Classe", value_name="Proporcao")
    nome_labels = {
        "p_gord": "Capim Gordura",
        "p_nat": "Plantas Nativas",
        "p_solo": "Solo Exposto",
        "p_outros": "Outros"
    }
    df_long["Classe_Nome"] = df_long["Classe"].map(nome_labels)
    
    sns.boxplot(data=df_long, x="Classe_Nome", y="Proporcao", ax=axes[0], palette="Set2", width=0.5)
    sns.stripplot(data=df_long, x="Classe_Nome", y="Proporcao", ax=axes[0], color="black", alpha=0.4, jitter=0.2)
    axes[0].set_title("Distribuição das Proporções por Classe de Cobertura")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Proporção na Parcela (0.0 a 1.0)")
    axes[0].set_ylim(-0.05, 1.05)
    
    if "p_gord" in gdf_parc.columns and "p_nat" in gdf_parc.columns:
        sns.scatterplot(data=gdf_parc, x="p_nat", y="p_gord", hue="p_solo", size="area_m2",
                        palette="viridis", ax=axes[1], sizes=(40, 160), alpha=0.85)
        axes[1].set_title("Relação Invasora vs. Nativas (Colorido por Solo Exposto)")
        axes[1].set_xlabel("Proporção Plantas Nativas (p_nat)")
        axes[1].set_ylabel("Proporção Capim Gordura (p_gord)")
        axes[1].legend(title="Solo / Área (m²)", bbox_to_anchor=(1.05, 1), loc='upper left')
        
    fig.savefig(FIGURES_DIR / "distribuicao_cobertura_solo.png", bbox_inches="tight")
    plt.close(fig)

    # Figura 3: Histograma das Áreas das Parcelas
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    sns.histplot(gdf_parc["area_m2"], bins=15, kde=True, color="#2b5c8f", ax=ax)
    ax.axvline(25.0, color="#d95f02", linestyle="--", linewidth=2, label="Área Teórica (5x5m = 25 m²)")
    ax.set_title("Distribuição da Área Real dos Polígonos das Parcelas")
    ax.set_xlabel("Área Calculada (m²)")
    ax.set_ylabel("Frequência de Parcelas")
    ax.legend()
    fig.savefig(FIGURES_DIR / "auditoria_areas_parcelas.png", bbox_inches="tight")
    plt.close(fig)

    # Figura 4: Comparativo Espectral entre Voos
    if amostras_espectrais:
        # Pega as bandas presentes
        primeiro_voo = list(amostras_espectrais.keys())[0]
        bandas_ativas = [b for b in amostras_espectrais[primeiro_voo].keys() if len(amostras_espectrais[primeiro_voo][b]) > 0]
        
        n_b = len(bandas_ativas)
        if n_b > 0:
            n_cols = math.ceil(np.sqrt(n_b))
            n_rows = math.ceil(n_b / n_cols)

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows), squeeze=False)
            axes_flat = axes.flatten()

            cores = sns.color_palette("tab10", n_colors=len(amostras_espectrais))
            for b_idx, b_name in enumerate(bandas_ativas):
                ax = axes_flat[b_idx]
                for v_idx, (voo_nome, b_dict) in enumerate(amostras_espectrais.items()):
                    if b_name in b_dict and len(b_dict[b_name]) > 0:
                        sns.kdeplot(b_dict[b_name], ax=ax, label=voo_nome,
                                    color=cores[v_idx], alpha=0.7, linewidth=1.5)
                ax.set_title(b_name)
                ax.set_xlabel("Reflectância (DN)")
                if b_idx % round(np.sqrt(n_b)) == 0:
                    ax.set_ylabel("Densidade")
                else:
                    ax.set_ylabel("")
            
            for ax_vazio in axes_flat[n_b:]:
                ax_vazio.axis("off")
                    
            handles, labels = axes_flat[0].get_legend_handles_labels()
            if len(axes_flat) > n_b:
                axes_flat[n_b].legend(handles, labels, loc="center", frameon=False)
            else:
                fig.legend(handles, labels, loc="lower center", ncol=len(amostras_espectrais), bbox_to_anchor=(0.5, -0.02))
            fig.suptitle("Diagnóstico Espectral por Voo (Distribuição Radiométrica)", fontsize=13, weight="bold")
            fig.savefig(FIGURES_DIR / "perfil_radiometrico_voos.png", bbox_inches="tight")
            plt.close(fig)
            
    logging.info("Todas as figuras foram geradas com sucesso.")


# =============================================================================
# 5. RELATÓRIO EM MARKDOWN
# =============================================================================
def gerar_relatorio_markdown(gdf_rasters, gdf_parc, stats_resumo):
    logging.info("Compilando relatório executivo em Markdown...")
    md_path = OUTPUT_DIR / "relatorio_diagnostico.md"
    
    total_parcelas = len(gdf_parc)
    parcelas_soma_errada = gdf_parc[gdf_parc["status_soma"] == "DIVERGENTE"]
    n_soma_errada = len(parcelas_soma_errada)
    parcelas_area_anomala = gdf_parc[(gdf_parc["area_m2"] < 22.5) | (gdf_parc["area_m2"] > 27.5)]
    voos_contagem = gdf_parc["voo_espacial"].value_counts().to_dict()
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Relatório de Diagnóstico e Auditoria de Dados de Campo e Drone\n\n")
        f.write("**Projeto:** Modelagem de Invasão de Capim-Gordura (*Melinis minutiflora*) via Imagens de Drone\n")
        f.write("**Localização:** Chapada dos Veadeiros - GO\n")
        f.write(f"**Data da Auditoria:** {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}\n\n")
        f.write("---\n\n")
        
        f.write("## 1. Resumo Executivo da Auditoria\n\n")
        f.write(f"- **Total de Parcelas Amostradas:** {total_parcelas}\n")
        f.write(f"- **Parcelas com Soma de Proporção Íntegra (≈ 100%):** {total_parcelas - n_soma_errada} / {total_parcelas}\n")
        if n_soma_errada > 0:
            f.write(f"  - **Alerta:** {n_soma_errada} parcelas apresentaram soma de proporções diferente de 1.0.\n")
        else:
            f.write("  - Todas as parcelas têm fechamento perfeito de 100% na composição de cobertura.\n")
            
        f.write(f"- **Dimensões Físicas dos Polígonos:**\n")
        f.write(f"  - Área média: **{gdf_parc['area_m2'].mean():.2f} m²** (Mín: {gdf_parc['area_m2'].min():.2f} m², Máx: {gdf_parc['area_m2'].max():.2f} m²)\n")
        f.write(f"  - Parcelas com desvio > 10% da área teórica de 25 m²: **{len(parcelas_area_anomala)}**\n\n")
        
        f.write("## 2. Metadados e Consistência dos Rasters de Voo\n\n")
        if gdf_rasters is not None and not gdf_rasters.empty:
            f.write("| Voo | Categoria | CRS | Resolução X (cm) | Resolução Y (cm) | Dtype | Bandas |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for _, r in gdf_rasters.iterrows():
                f.write(f"| {r['voo']} | {r['categoria']} | `{r['crs']}` | **{r['gsd_x_cm']} cm** | **{r['gsd_y_cm']} cm** | `{r['dtype']}` | {r['n_bandas']} |\n")
            f.write("\n")
            
        f.write("## 3. Distribuição das Parcelas por Voo\n\n")
        f.write("| Voo Detectado | Quantidade de Parcelas |\n")
        f.write("| :--- | :--- |\n")
        for voo_k, v_count in voos_contagem.items():
            f.write(f"| {voo_k} | {v_count} |\n")
        f.write("\n")
        
        f.write("## 4. Estatísticas Descritivas das Variáveis de Resposta\n\n")
        f.write(stats_resumo.to_markdown())
        f.write("\n\n")
        

    logging.info("Relatório salvo com sucesso em: %s", md_path)


# =============================================================================
# FLUXO DE EXECUÇÃO PRINCIPAL
# =============================================================================
def main():
    print("""
    =======================================================================
     SISTEMA DE AUDITORIA E CURADORIA DE DADOS MULTIESPECTRAIS (UAV / DRONE)
    =======================================================================
    """)
    setup_environment()
    
    gdf_rasters, amostras_espectrais = auditar_rasters()
    gdf_parc, stats_resumo = auditar_parcelas(gdf_rasters)
    
    if gdf_parc is not None:
        gerar_visualizacoes(gdf_rasters, gdf_parc, amostras_espectrais)
        gerar_relatorio_markdown(gdf_rasters, gdf_parc, stats_resumo)
        
    logging.info("Auditoria concluída com sucesso! Verifique a pasta 'diagnostico_output/'.")

if __name__ == "__main__":
    main()
