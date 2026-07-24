#==============================================================
# CAPIM-GORDURA × VARIÁVEIS AMBIENTAIS
# PCA (2) e Modelagem (3)
#==============================================================

#==============================================================
# Pacotes
#==============================================================

library(readxl)
library(FactoMineR)
library(factoextra)
library(ggplot2)
library(ggrepel)
library(viridis)

library(car)
library(performance)
library(glmmTMB)
library(DHARMa)
library(MuMIn)

#==============================================================
# 1. IMPORTAÇÃO DOS DADOS
#==============================================================

dados <- read_excel("dados_gerais.xlsx")

str(dados)
summary(dados)

#==============================================================
# 2. ANÁLISE DE COMPONENTES PRINCIPAIS (PCA)
#==============================================================

#--------------------------------------------------------------
# Seleção das variáveis
#--------------------------------------------------------------

# Variáveis ambientais (ativas)

ambientais <- dados[, c(
  "perc_dossel",
  "perc_cascalho",
  "perc_areia",
  "n_arv",
  "n_cup",
  "d_med",
  "area_b",
  "umidade"
)]

# Variáveis suplementares

suplementares <- dados[, c(
  "perc_gord",
  "perc_nat",
  "perc_sex",
  "perc_outros"
)]

# Base utilizada na PCA

dados_pca <- cbind(ambientais, suplementares)

#--------------------------------------------------------------
# Execução da PCA
#--------------------------------------------------------------

res.pca <- PCA(
  dados_pca,
  scale.unit = TRUE,
  quanti.sup = 9:12,
  graph = FALSE
)

#--------------------------------------------------------------
# Variância explicada
#--------------------------------------------------------------

eig <- get_eigenvalue(res.pca)

print(eig)

fviz_eig(
  res.pca,
  addlabels = TRUE,
  ylim = c(0,100)
)

#--------------------------------------------------------------
# Gráficos da PCA
#--------------------------------------------------------------

# Contribuição das variáveis

fviz_pca_var(
  res.pca,
  col.var = "contrib",
  gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
  repel = TRUE
)

# Parcelas

fviz_pca_ind(
  res.pca,
  geom = "point",
  pointsize = 3,
  col.ind = "steelblue",
  repel = TRUE
)

# Biplot

fviz_pca_biplot(
  res.pca,
  repel = TRUE,
  col.var = "red",
  col.ind = "black",
  pointsize = 3
)

#--------------------------------------------------------------
# Resultados numéricos
#--------------------------------------------------------------

# Correlação das variáveis suplementares com os componentes

res.pca$quanti.sup$coord
res.pca$quanti.sup$cos2

# Coordenadas das parcelas

coord_parcelas <- as.data.frame(res.pca$ind$coord)
coord_parcelas$Parcela <- dados$parcela

coord_parcelas

# Loadings

loadings <- as.data.frame(res.pca$var$coord)

loadings

# Contribuição das variáveis

res.pca$var$contrib

# Qualidade de representação

res.pca$var$cos2

#--------------------------------------------------------------
# Biplot personalizado
# Parcelas coloridas pela cobertura de capim-gordura
#--------------------------------------------------------------

ind <- as.data.frame(res.pca$ind$coord)

ind$Parcela <- dados$parcela
ind$Capim_gord <- dados$perc_gord

vars <- as.data.frame(res.pca$var$coord[,1:2])

vars$Variavel <- c(
  "Dossel",
  "Cascalho",
  "Areia",
  "Nº árvores",
  "Nº cupinzeiros",
  "Diâmetro médio",
  "Área basal",
  "Umidade"
)

sup <- as.data.frame(res.pca$quanti.sup$coord[,1:2])

sup$Variavel <- c(
  "Capim-gordura",
  "Capim nativo",
  "Solo exposto",
  "Outros"
)

# Ampliação das setas

mult <- 3.2

vars[,1:2] <- vars[,1:2] * mult
sup[,1:2]  <- sup[,1:2]  * mult

pc1 <- round(eig[1,2],1)
pc2 <- round(eig[2,2],1)

pca_gordura <- ggplot() +
  
  geom_point(
    data = ind,
    aes(Dim.1, Dim.2, colour = Capim_gord),
    size = 4
  ) +
  
  geom_text_repel(
    data = ind,
    aes(Dim.1, Dim.2, label = Parcela),
    size = 3.8,
    colour = "black",
    max.overlaps = Inf
  ) +
  
  geom_segment(
    data = vars,
    aes(
      x = 0,
      y = 0,
      xend = Dim.1,
      yend = Dim.2
    ),
    colour = "firebrick3",
    linewidth = 1,
    arrow = arrow(length = unit(0.25, "cm"))
  ) +
  
  geom_text_repel(
    data = vars,
    aes(Dim.1, Dim.2, label = Variavel),
    colour = "firebrick3",
    fontface = "bold",
    size = 4.5
  ) +
  
  geom_segment(
    data = sup,
    aes(
      x = 0,
      y = 0,
      xend = Dim.1,
      yend = Dim.2
    ),
    colour = "dodgerblue3",
    linewidth = 1,
    linetype = 2,
    arrow = arrow(length = unit(0.25, "cm"))
  ) +
  
  geom_text_repel(
    data = sup,
    aes(Dim.1, Dim.2, label = Variavel),
    colour = "dodgerblue3",
    fontface = "bold",
    size = 4.5
  ) +
  
  geom_hline(
    yintercept = 0,
    colour = "grey70",
    linetype = 2
  ) +
  
  geom_vline(
    xintercept = 0,
    colour = "grey70",
    linetype = 2
  ) +
  
  scale_colour_viridis_c(
    option = "D",
    limits = c(0,100),
    breaks = c(0,25,50,75,100),
    name = "Capim-gordura (%)",
    oob = scales::squish
  ) +
  
  labs(
    x = paste0("PC1 (", pc1, "%)"),
    y = paste0("PC2 (", pc2, "%)")
  ) +
  
  coord_equal() +
  
  theme_classic(base_size = 15)

pca_gordura

# Exportação

ggsave(
  "PCA_capim_gordura.png",
  plot = pca_gordura,
  width = 35,
  height = 20,
  units = "cm",
  dpi = 600,
  bg = "white"
)

#==============================================================
# 3. MODELAGEM
#==============================================================

#--------------------------------------------------------------
# Modelo linear inicial
# Utilizado apenas para verificar colinearidade
#--------------------------------------------------------------

m0 <- lm(
  perc_gord ~
    perc_dossel +
    perc_cascalho +
    n_arv +
    n_cup +
    area_b +
    umidade,
  data = dados
)

summary(m0)

#--------------------------------------------------------------
# Colinearidade entre preditores
#--------------------------------------------------------------

vif(m0)

check_collinearity(m0)

#--------------------------------------------------------------
# Distribuição da variável resposta
#--------------------------------------------------------------

dados$gord <- dados$perc_gord / 100

hist(
  dados$perc_gord,
  main = "Cobertura de capim-gordura",
  xlab = "Cobertura (%)"
)

sum(dados$gord == 0)
sum(dados$gord == 1)

#--------------------------------------------------------------
# Padronização das variáveis preditoras
# Necessária para comparar a magnitude dos efeitos
#--------------------------------------------------------------

dados_z <- dados

preditoras <- c(
  "perc_dossel",
  "perc_cascalho",
  "n_arv",
  "n_cup",
  "area_b",
  "umidade"
)

dados_z[preditoras] <- scale(dados_z[preditoras])

#--------------------------------------------------------------
# Modelo Tweedie
# Adequado para variável contínua com excesso de zeros
#--------------------------------------------------------------

m_tw <- glmmTMB(
  perc_gord ~
    perc_dossel +
    perc_cascalho +
    n_arv +
    n_cup +
    area_b +
    umidade,
  family = tweedie(link = "log"),
  data = dados_z
)

summary(m_tw)

#--------------------------------------------------------------
# Diagnóstico do modelo global
#--------------------------------------------------------------

res <- simulateResiduals(m_tw)

plot(res)

testUniformity(res)
testDispersion(res)
testZeroInflation(res)

#--------------------------------------------------------------
# Seleção de modelos por AICc
#--------------------------------------------------------------

options(na.action = "na.fail")

dd <- dredge(m_tw)

subset(dd, delta < 2)

#--------------------------------------------------------------
# Melhor modelo
#--------------------------------------------------------------

modelo_final <- get.models(dd, 1)[[1]]

summary(modelo_final)

#--------------------------------------------------------------
# Média dos modelos competitivos (ΔAICc < 2)
#--------------------------------------------------------------

avg <- model.avg(
  dd,
  subset = delta < 2
)

summary(avg)

# Importância relativa das variáveis

sw(avg)

#--------------------------------------------------------------
# Diagnóstico do modelo final
#--------------------------------------------------------------

res_final <- simulateResiduals(modelo_final)

plot(res_final)

testUniformity(res_final)
testDispersion(res_final)
testZeroInflation(res_final)
```
