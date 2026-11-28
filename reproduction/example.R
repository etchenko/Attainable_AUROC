# Run from the project root with Rscript reproduction/example.R.
source("reproduction/attainable_auc.R")

set.seed(20261015)
n <- 600L
horizon <- 1
primary <- rexp(n)
competing <- rexp(n)
censor <- rexp(n, rate = .4)
first_event <- pmin(primary, competing)
time <- pmin(first_event, censor, horizon)
cause <- ifelse(first_event <= censor & first_event <= horizon,
                ifelse(primary < competing, 1L, 2L), 0L)

# Round follow-up to monthly bins and compare three dependence assumptions.
recorded <- ceiling(time * 12) / 12
print(attainable_auc(recorded, cause, horizon, theta = c(0, .5, 1)),
      row.names = FALSE)
