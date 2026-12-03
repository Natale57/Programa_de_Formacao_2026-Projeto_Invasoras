# 🪴 Programa de Formação em Ecologia Quantitativa Serrapilheira 2026 - Curso de Inverno: Mapeando Gramíneas Invasoras 👽
Este repositório se refere ao projeto realizado no curso de Inverno do Programa de Formação em Ecologia Quantitativa do Instituto Serrapilheira em 2026, realizado do dia 3 ao 27 de Julho. O objetivo do projeto era avaliar o potencial de imagens multiespectrais obtidas por veículo aéreo não tripulado (VANT) para diferenciar gramíneas exóticas invasoras em formações campestres do Cerrado, verificando se as diferenças espectrais entre *Melinis minutiflora*, *Brachiaria spp.* e os demais elementos da paisagem permitem sua classificação automática por meio de algoritmos de aprendizado de máquina. 
* **Parte 1:** Modelo de classificação (*Random Forest*) para identificação de capim Braquiária na região Norte do Parque Nacional da Chapada dos Veadeiros (PNCV)
* **Parte 2:** Modelo de regressão (*Random Forest*) para mapeamento da cobertura de Capim-gordura na RPPN Fazenda Miraflores
* **Parte 3:** Caracterização das variáveis ecológicas relacionadas à invasão de Capim-gordura.
##  _Parte 1:_ Mapear a presença de Braquiária na região de Santana (PNCV) através de sensoriamento remoto por drone multiespectral e modelo de classificação supervisionada
### Área de estudo
O estudo foi conduzido em áreas campestres do Cerrado localizadas no município de Cavalcante, Goiás, abrangendo o setor norte do Parque Nacional da Chapada dos Veadeiros (Fazenda Santana) e a Fazenda Miraflores, uma Reserva Particular do Patrimônio Natural (RPPN) situada no entorno do parque. Ambas as áreas apresentam diferentes graus de invasão por gramíneas exóticas, principalmente Brachiaria spp. e Melinis minutiflora.

### Coleta de dados
Foram definidos pontos de referência geográfica representando seis classes de cobertura do solo: braquiária viva, braquiária seca, capim-gordura, capim nativo, solo exposto e uma classe denominada "outros", composta por elementos como árvores, troncos caídos e cupinzeiros. Os pontos foram obtidos com GPS em locais visualmente representativos para o objeto observado, buscando representar adequadamente a variabilidade espectral de cada classe. Após o levantamento dos pontos, foi realizado sobrevoo utilizando um veículo aéreo não tripulado (drone) Mavic 3 Multispectral (M3M), operando a aproximadamente 100 m de altura, com sobreposição de imagens de 75%. Todos os voos foram realizados próximos ao meio-dia, sob condições homogêneas de luminosidade, visando minimizar efeitos de sombreamento e variações na iluminação da área alvo de estudo.

### Processamento das imagens
As imagens obtidas foram processadas em ambiente SIG para geração do mosaico multiespectral. Os pontos coletados em campo foram revisados visualmente sobre o ortomosaico e, quando necessário, reposicionados para coincidir com a cobertura efetivamente observada, considerando a incerteza inerente ao posicionamento do GPS. Adicionalmente, novos pontos de treinamento foram delimitados manualmente no QGIS em áreas homogêneas de cada classe, ampliando a representatividade da base amostral. As análises espectrais foram realizadas no software R utilizando os pacotes terra, sf, caret e ranger. Inicialmente foram removidas bandas redundantes e realizada agregação espacial da resolução das imagens para redução do ruído espectral. Em seguida, foram calculados os índices espectrais NDVI (Normalized Difference Vegetation Index) e NDWI (Normalized Difference Water Index), além de métricas de textura derivadas do NDVI por meio do desvio-padrão. As bandas espectrais, os índices de vegetação e as métricas de textura foram integrados em um único conjunto de covariáveis utilizado nas etapas subsequentes de classificação.

### Classificação supervisionada
Os pontos amostrais foram divididos em conjuntos independentes de treinamento e validação. Para cada ponto foram extraídos os valores das bandas espectrais, índices e métricas de textura. A classificação supervisionada foi realizada utilizando o algoritmo Random Forest, implementado pelo pacote caret, com 250 árvores de decisão. O modelo treinado foi aplicado a todo o mosaico multiespectral para gerar o mapa temático das classes de cobertura. O desempenho da classificação foi avaliado utilizando o conjunto independente de validação por meio de matriz de confusão e estimativas de acurácia global.

ARQUIVOS REFERENTES À PARTE 1:
* data/Part_1/Shapefile_Santana <- Imagem processada da area de estudo 
* code/Part_1/rf_classification.R <- Modelo de Classificação
* images/Part_1/modelo_v4.tif <- Output do modelo em forma .tif
* images/Part_1/Santana_classificação.png <- Output do modelo em forma de .png
## _Parte 2:_ Mapear o grau de cobertura de Capim-gordura na RPPN Miraflores através de sensoriamento remoto por drone multiespectral e modelo de classificação supervisionada
METOLOGIA PARTE 2
LISTAR ARQUIVOS REFERENTES A PARTE 2
## _Parte 3:_ Caracterizar os fatores abióticos que permitem a invasão de Capim-gordura na RPPN Miraflores
METOLOGIA PARTE 3
LISTAR ARQUIVOS REFERENTES A PARTE 3
## OPCIONAL: EQUIPE
BIO BREVE DE CADA INTEGRANTE
