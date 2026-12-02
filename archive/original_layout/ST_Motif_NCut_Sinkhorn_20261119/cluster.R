suppressPackageStartupMessages(library(mclust))
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv("embedding_for_r.csv", header = FALSE))
target <- as.integer(args[1]); seed <- as.integer(args[2])
valid <- function(fit) {
    !is.null(fit) && !is.null(fit$classification) && isTRUE(fit$modelName == "EEE") &&
        isTRUE(fit$G == target) && all(is.finite(fit$z)) && all(is.finite(fit$parameters$variance$sigma))
}
set.seed(seed)
fit <- tryCatch(Mclust(x, G=target, modelNames="EEE", verbose=FALSE), error=function(e) NULL)
fallback <- 0L
if (!valid(fit)) {
    set.seed(seed)
    fit <- tryCatch(Mclust(x, G=target, modelNames="EEE", verbose=FALSE, prior=priorControl()), error=function(e) NULL)
    fallback <- 1L
}
if (!valid(fit)) stop("Requested EEE fit failed, including the fixed EEE prior fallback")
to_csv <- function(a,name) write.table(a,name,sep=",",row.names=FALSE,col.names=FALSE)
to_csv(fit$classification,"assignments.csv")
if (args[3] == "parameters") {
    to_csv(t(fit$parameters$mean),"centers.csv")
    sigma <- fit$parameters$variance$sigma
    if (length(dim(sigma))==3) sigma <- sigma[,,1]
    to_csv(sigma,"covariance.csv")
    to_csv(fit$parameters$pro,"proportions.csv")
    # The stored EM z may precede the final parameter update at mclust's tolerance.
    posterior <- predict(fit, newdata=x)$z
    if (is.null(posterior) || !all(is.finite(posterior))) stop("Final EEE posterior failed")
    to_csv(posterior,"posterior.csv")
    cat("max final posterior versus stored EM z",max(abs(posterior-fit$z)),"\n")
}
cat("mclust",as.character(packageVersion("mclust")),"model EEE groups",fit$G,"fallback",fallback,
    "loglik",format(fit$loglik,digits=16),"BIC",fit$bic,"\n")
