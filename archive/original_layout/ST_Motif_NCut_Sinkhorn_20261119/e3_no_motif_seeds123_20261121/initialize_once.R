
suppressPackageStartupMessages(library(mclust))
args <- commandArgs(trailingOnly=TRUE)
x <- as.matrix(read.csv("embedding_for_r.csv",header=FALSE))
k <- as.integer(args[1])
seed <- as.integer(args[2])
set.seed(seed)
fit <- Mclust(x,G=k,modelNames="EEE",verbose=FALSE)
if(is.null(fit) || is.null(fit$classification) || fit$G!=k || fit$modelName!="EEE") stop("Single intermediate EEE failed")
out <- function(x,n) write.table(x,n,sep=",",row.names=FALSE,col.names=FALSE)
out(t(fit$parameters$mean),"centers.csv")
cov <- fit$parameters$variance$sigma
if(length(dim(cov))==3) cov <- cov[,,1]
out(cov,"covariance.csv")
out(fit$parameters$pro,"proportions.csv")
out(predict(fit,newdata=x)$z,"posterior.csv")
cat("intermediate EEE, seed",seed,", calls 1, groups",fit$G,"\n")

