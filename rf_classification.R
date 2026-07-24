###### MODELO SANTANA V.3
###### July 23th 2026
###### Natale C. Dias 

#####
## Packages
library(terra)
library(sf)
library(caret)
library(ranger)
library(blockCV)
library(ggplot2)
library(dplyr)

#####
## Functions
#All these functions work only internally to facilitate workflow
#cv_load <- loads test or training data from an specific CV block
cv_load <- function(type, k){
  if (type == "train"){
    j = 1
  } else if (type == "test"){
    j = 2
  }
  ####
  
  AGU_ <- AGU[unlist(c(cv_AGU$folds_list[[k]][j])),]
  ARV_ <- ARV[unlist(c(cv_ARV$folds_list[[k]][j])),]
  BRA_ <- BRA[unlist(c(cv_BRA$folds_list[[k]][j])),]
  SEX_ <- SEX[unlist(c(cv_SEX$folds_list[[k]][j])),]
  NAT_ <- NAT[unlist(c(cv_NAT$folds_list[[k]][j])),]
  
  ####
  AGU_dados_ <- extract(covs, AGU_, cells = TRUE); AGU_dados_$ID <- AGU_$name
  ARV_dados_ <- extract(covs, ARV_, cells = TRUE); ARV_dados_$ID <- ARV_$name
  BRA_dados_ <- extract(covs, BRA_, cells = TRUE); BRA_dados_$ID <- BRA_$name
  SEX_dados_ <- extract(covs, SEX_, cells = TRUE); SEX_dados_$ID <- SEX_$name
  NAT_dados_ <- extract(covs, NAT_, cells = TRUE); NAT_dados_$ID <- NAT_$name
  
  output <- rbind(AGU_dados_, ARV_dados_, BRA_dados_, SEX_dados_, NAT_dados_)
  return(output)
}
  
model <- function(train.data){
  rf_ <- train(ID ~ ., data = train.data, method = "rf",
               metric = "Accuracy", ntree = 250)
  
  preds <- predict(rf_, all_data)
  
  output <- rast(ext(covs), ncols=ncol(covs), nrows=nrow(covs), crs = crs(covs))
  output[nonNA] = preds
  
  imp <- varImp(rf_)
  output = list(output, imp)
  return(output)
}
  
acc <- function(model, test.data, train.data){
  NtoS <- function(x){
    a = levels(train.data$ID)
    return(a[x])
  }
  pred_AGU <- model[test.data[(test.data$ID=="AGU"),]$cell]
  pred_AGU[,1] <- NtoS(pred_AGU[,1])
  
  pred_ARV <- model[test.data[(test.data$ID=="ARV"),]$cell]
  pred_ARV[,1] <- NtoS(pred_ARV[,1])
  
  pred_BRA <- model[test.data[(test.data$ID=="BRA"),]$cell]
  pred_BRA[,1] <- NtoS(pred_BRA[,1])
  
  pred_SEX <- model[test.data[(test.data$ID=="SEX"),]$cell]
  pred_SEX[,1] <- NtoS(pred_SEX[,1])
  
  pred_NAT <- model[test.data[(test.data$ID=="NAT"),]$cell]
  pred_NAT[,1] <- NtoS(pred_NAT[,1])
  
  pred <- c(pred_AGU[,1], pred_ARV[,1], pred_BRA[,1],
            pred_SEX[,1], pred_NAT[,1])
  pred <- as.factor(pred)
  
  truth <- as.factor(test.data$ID)
  
  output <- confusionMatrix(data = pred, reference = truth)
  return(output)
}
#####
## Loading images
setwd("C:/Users/User/Documents/OVNIs")
raster <- rast("santana1.tif")
dem <- rast("santana1_dem.tif")
## Removing repeated bands
raster <- raster[[c(1,4:7)]]

## Resampling
res(raster)*111*1000*35.9
raster <- aggregate(raster, fact=35.9, fun=mean, na.rm = T)
dem <- resample(dem, raster, method = "bilinear")

## Calculating NDVI, NDWI and SAVI
ndvi <- (raster[[5]] - raster[[3]]) / (raster[[5]] + raster[[3]])
ndwi <- (raster[[2]] - raster[[5]]) / (raster[[2]] + raster[[5]])
savi <- ((raster[[5]] - raster[[3]]) / (raster[[5]] + raster[[3]] + 0.5)) * (1 + 0.5)


## Deriving texture information
dem_text_7 <- focal(dem, w=matrix(1, ncol=7, nrow=7), fun = sd, na.rm=TRUE)


## Stacking bands
covs <- rast(list(raster, ndvi,
                  #ndvi_text_7, ndvi_text_5,
                  dem_text_7, ndwi, savi))
covariables <- c("B", "G", "R", "RE", "NIR", "NDVI",
                 #"NDVI_text7", "NDVI_text5",
                 "DEM_text7", "NDWI", "SAVI")
names(covs) <- covariables
## Setting fill values as NAs
covs[[2]][covs[[2]]>60000] <- NA

#####
## Loading and Transforming reference data
labs <-na.omit( st_read("pontos_santana.shp"))

## Fixing classes
for (i in 1:nrow(labs)){
  if (labs$name[i] == "BSC"|labs$name[i] == "BVD"){
    labs$name[i] = "BRA"
  } else if (labs$name[i] == "CNT"||labs$name[i] == "SLE"){
    labs$name[i] = "SEX"
  }
}

## Separating classes

AGU <- labs[labs$name=="AGU",]
ARV <- labs[labs$name=="ARV",]
BRA <- labs[labs$name=="BRA",]
SEX <- labs[labs$name=="SEX",]
NAT <- labs[labs$name=="NAT",]


#####
## Creating blocks
k=7
set.seed(11)
sf_binary <- labs %>%
  mutate(
    class_A = ifelse(name == "AGU", 1, 0),
    class_B = ifelse(name == "ARV", 1, 0),
    class_C = ifelse(name == "BRA", 1, 0),
    class_D = ifelse(name == "NAT", 1, 0),
    class_E = ifelse(name == "SEX", 1, 0)
  )
sf_binary <- st_transform(sf_binary, crs = 32723)
range_result <- cv_spatial_autocor(
  x = sf_binary, 
  column = c("class_A", "class_B", "class_C", "class_D", "class_E")
)
print(range_result$range)

cv_AGU <- cv_spatial(x = AGU, column = "name", k = k, plot = FALSE, 
                     hexagon = TRUE, selection = "random", size = 10)
cv_ARV <- cv_spatial(x = ARV, column = "name", k = k, plot = FALSE,
                     hexagon = TRUE, selection = "random", size = 30)
cv_BRA <- cv_spatial(x = BRA, column = "name", k = k, plot = FALSE,
                     hexagon = TRUE, selection = "random", size = 30)
cv_SEX <- cv_spatial(x = SEX, column = "name", k = k, plot = FALSE,
                     hexagon = TRUE, selection = "random", size = 30)
cv_NAT <- cv_spatial(x = NAT, column = "name", k = k, plot = FALSE,
                     hexagon = TRUE, selection = "random", size = 30)



#####
## Loading training data
df_treino <- cv_load("train", 6)
df_treino$cell <- NULL
df_treino$ID <- as.factor(df_treino$ID)

## Training RF
rf <- train(ID ~ ., data = df_treino, method = "rf",
            metric = "Accuracy", ntree = 250)


## Classifying entire raster
sum_noNA <- !is.na(sum(covs))
nonNA <- which(sum_noNA[]==1)
all_data <- covs[nonNA]
all_data <- as.data.frame(all_data)

preds <- predict(rf, all_data)

map <- rast(ext(covs), ncols=ncol(covs), nrows=nrow(covs), crs = crs(covs))
map[nonNA] <- preds
plot(map)

## Cropping borders
b <- boundaries(map, classes = FALSE, inner = TRUE, directions = 8,
                falseval = NA)
d <- distance(b)
map_masked <- mask(map, d < 10, maskvalues = TRUE)
rf
plot(map_masked)

#####
## Accuracy assesment 

cm <- acc(map, cv_load("test", 6), df_treino)
ggplot(as.data.frame(cm$table), aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), vjust = 0.5, size = 4) +
  scale_fill_gradient(low = "yellow", high = "purple") +
  theme_minimal() +
  labs(title = "Matriz de Confusão",
       x = "Real",
       y = "Predito")

#####
## Crossvalidation
accuracy <- c()
kappa <- c()
models <- data.frame()

for (i in 1:k){
  dados_treino <- cv_load("train", i)
  dados_treino$cell <- NULL
  dados_treino$ID <- as.factor(dados_treino$ID)
  dados_teste <- cv_load("test", i)
  
  v <- model(dados_treino)
  cm_ <- acc(unlist(v[[1]]), dados_teste, dados_treino)
  
  accuracy <- c(accuracy, cm_[['overall']][1])
  kappa <- c(kappa, cm_[['overall']][2])
  models <- c(models, v[[2]][[1]])
  
}

accuracy
mean(accuracy)
sd(accuracy)

kappa
mean(kappa)
sd(kappa)

## Evaluating Predictors
Imps <- data.frame(models[[1]], models[[2]], models[[3]], models[[4]], 
                   models[[5]], models[[6]], models[[7]])
Imps = as.data.frame(t(Imps))

colnames(Imps) <- covariables

Imps = data.frame(pred = c(rep("B", k), rep("G", k), rep("R", k),
                           rep("RE", k), rep("NIR", k), rep("NDVI", k),
                           # rep("NDVI_text7", k), rep("NDVI_text5", k),
                           rep("DEM_text7", k), rep("NDWI", k), rep("SAVI", k)),
                  value = c(Imps$B, Imps$G, Imps$R, Imps$RE, Imps$NIR, Imps$NDVI,
                            #Imps$NDVI_text7,Imps$NDVI_text5,
                            Imps$DEM_text7, Imps$NDWI, Imps$SAVI))

ggplot(Imps)+
  geom_boxplot(aes(x=pred, y=value), col="goldenrod4", fill="goldenrod")+
  labs(title = "Importância das Preditoras (7 folds)",
       x = "Variáveis Preditoras",
       y = "Valor de Importância")+
  theme_minimal()

writeRaster(map_masked, filename = "modelo_v4.tif", 
            gdal = c("COMPRESS=LZW"), overwrite = TRUE)
