# Example 1: quantile regression
library(quantreg) 
library(parallel) 
# the GPC package of Syring & Martin (2019)
library(devtools)
devtools::install_github("nasyring/GPC", subdir = "GPC")
library(GPC)

## Functions
## function to simulate data 
simulate <- function(n) {
  x <- rchisq(n, df = 2)
  list(y = 2 + (x - 2) + rnorm(n, 0, 2), X = cbind(1, x - 2))
}

## Loss function
check_loss_sum <- function(theta, y, X) {
  u <- y - drop(X %*% theta)
  sum(u * (tau - (u < 0)))
}

## Moment condition for BETEL and function to get ETEL
log_etel <- function(theta, y, X) {
  u <- y - drop(X %*% theta)
  g <- X * (tau - (u < 0))
  lam <- rep(0, ncol(X)); converged <- FALSE
  for (it in 1:60) {
    a <- drop(g %*% lam); a <- a - max(a)
    w <- exp(a); w <- w / sum(w)
    grad <- colSums(g * w)
    if (sqrt(sum(grad^2)) < 1e-9) { converged <- TRUE; break }
    H <- crossprod(g, g * w) - tcrossprod(grad)
    step <- solve(H, grad)
    if (is.null(step)) return(-Inf)
    lam <- lam - step
    if (sqrt(sum(lam^2)) > 1e3) return(-Inf)
  }
  if (!converged) return(-Inf)
  a <- drop(g %*% lam); mx <- max(a)
  sum(a - (mx + log(sum(exp(a - mx)))))
}

## Random-walk Metropolis for Gibbs posterior for a given learning rate
rwm <- function(logpost, init, prop_cov, iters) {
  p <- length(init)
  L <- t(chol(prop_cov * 2.38^2 / p))
  th <- init; lp <- logpost(th)
  out <- matrix(NA, iters, p)
  for (i in 1:iters) {
    prop <- th + drop(L %*% rnorm(p))
    lpp <- logpost(prop)
    if (log(runif(1)) < lpp - lp) { th <- prop; lp <- lpp }
    out[i, ] <- th
  }
  out
}

## sample the posterior for Gibbs posterior with a pre-conditioning step
sample_post <- function(logpost, init, cov0) {
  pilot <- rwm(logpost, init, cov0, 3000)[-(1:1000), ]
  draws <- rwm(logpost, pilot[nrow(pilot), ], cov(pilot), n_iter)
  draws[-(1:burn), ]
}

## logarithm of a matrix using eigen decomposition
logdet <- function(A) sum(log(eigen(A, symmetric = TRUE, only.values = TRUE)$values))

## function to calculate the coverage with posterior draws
covers <- function(draws, truth) {
  alpha <- 0.05
  q <- apply(draws, 2, quantile, probs = c(alpha / 2, 1 - alpha / 2))
  marg <- truth >= q[1, ] & truth <= q[2, ]
  joint <- all(marg)
  c(joint = unname(joint), beta0 = unname(marg[1]), beta1 = unname(marg[2]))
}

## GPC run for QR based on code from https://github.com/nasyring/GPC
gpc_eta <- function(y, X) {
  n <- length(y)
  x <- X[, 2]
  data <- cbind(x, y)                          # package format: column 1 = x, column 2 = y
  data_boot  <- matrix(0, n, 2 * B_gpc)        # columns (2b-1, 2b) = bootstrap sample b
  theta_boot <- matrix(0, B_gpc, 2)
  for (b in 1:B_gpc) {
    id <- sample(n, n, replace = TRUE)
    data_boot[, (2 * b - 1):(2 * b)] <- data[id, ]
    theta_boot[b, ] <- coef(rq(y[id] ~ x[id], tau = 0.5))
  }
  propvar <- 2.4 * mean(apply(theta_boot, 2, sd))   # proposal sd for the package's sampler
  
  w <- gpc_w0; t <- 1
  repeat {
    cover <- rcpp_parallel_qr(n, data, theta_boot, mean(theta_boot[, 1]), mean(theta_boot[, 2]),
                              propvar, data_boot, 0.05, M_gpc, B_gpc, w)
    diff <- mean(cover) - 0.95
    if (abs(diff) <= eps_gpc || t > max_t_gpc) break
    t <- t + 1
    w <- w + (1 + t)^(-0.51) * diff
  }
  c(eta = 2 * w, iterations = t, diff = diff)
}

## one iteration for Algorithms 1&2 and BETEL
one_dataset <- function(n, seed) {
  RcppParallel::setThreadOptions(numThreads = 1)
  set.seed(seed)
  d <- simulate(n); y <- d$y; X <- d$X; p <- ncol(X)
  fit <- rq(y ~ X - 1, tau = tau)
  th_hat <- coef(fit)

  # Estimates Hessian by the Powell kernel estimator
  u  <- residuals(fit)
  h  <- bw.nrd0(u)
  nV <- crossprod(X, X * dnorm(u / h)) / h
  cov0 <- solve(nV)  
  
  ## BETEL 
  t0 <- proc.time()[["elapsed"]]
  draws_B <- sample_post(function(th) log_etel(th, y, X), th_hat, cov0)
  Sigma_hat <- cov(draws_B)
  t_betel <- proc.time()[["elapsed"]] - t0

  # Algorithm 1
  ##run Gibbs posterior with eta0 
  t1 <- proc.time()[["elapsed"]]
  SigmaG0 <- cov(sample_post(function(th) {-eta0 * check_loss_sum(th, y, X)}, th_hat, cov0))
  eta1 <- eta0 * exp((logdet(SigmaG0) - logdet(Sigma_hat)) / p)
  draws1 <- sample_post(function(th) {-eta1 * check_loss_sum(th, y, X)}, th_hat, cov0)
  t_alg1 <- proc.time()[["elapsed"]] - t1

  # Algorithm 2 with BETEL
  t2 <- proc.time()[["elapsed"]]
  eta2 <- exp(-(logdet(Sigma_hat) + logdet(nV)) / p)
  draws2 <- sample_post(function(th) {-eta2 * check_loss_sum(th, y, X)}, th_hat, cov0)
  t_alg2 <- proc.time()[["elapsed"]] - t2
  
  # GPC
  t3 <- proc.time()[["elapsed"]]
  g <- gpc_eta(y, X)
  draws_gpc <- sample_post(function(th) -g[["eta"]] * check_loss_sum(th, y, X), th_hat, cov0)
  t_gpc <- proc.time()[["elapsed"]] - t3
  cov_gpc <- covers(draws_gpc, truth)
  
  # Algorithm 2 with the sandwich reference
  t4 <- proc.time()[["elapsed"]]
  nW <- crossprod(X * (tau - (u < 0)))          # sum of outer products of the scores
  eta2s <- exp((logdet(nV) - logdet(nW)) / p)
  draws2s <- sample_post(function(th) -eta2s * check_loss_sum(th, y, X), th_hat, cov0)
  t_alg2s <- proc.time()[["elapsed"]] - t4

  c(n = n, eta1 = eta1, eta2 = eta2, eta2s = eta2s,
    eta_gpc = g[["eta"]], gpc_iter = g[["iterations"]],
    alg1 = covers(draws1, truth), alg2 = covers(draws2, truth),
    alg2s = covers(draws2s, truth),
    betel = covers(draws_B, truth), gpc = cov_gpc,
    t_alg1 = t_alg1, t_alg2 = t_alg2, t_alg2s = t_alg2s,
    t_betel = t_betel, t_gpc = t_gpc)
}

## Implementation
tau      <- 0.5
ns       <- c(200,500,1000)
reps     <- 500       
eta0     <- 1         
n_iter   <- 10000     
burn     <- 2000
n_cores  <- 8
truth    <- c(2, 1)
eta_true <- dnorm(0, 0, 2) / (tau * (1 - tau))   # asymptotic eta*

## GPC settings 
B_gpc     <- 200       # bootstrap samples
M_gpc     <- 2000      # posterior draws per bootstrap sample
gpc_w0    <- 0.5       # starting value of the package's w (eta = 2 * w)
eps_gpc   <- 0.01      # tolerance on coverage
max_t_gpc <- 16        # maximum number of updates

jobs <- expand.grid(rep = 1:reps, n = ns)
res <- mclapply(seq_len(nrow(jobs)),
                function(j) one_dataset(jobs$n[j], 10000 * jobs$n[j] + jobs$rep[j]),
                mc.cores = n_cores)
res <- as.data.frame(do.call(rbind, res))
cols <- function(m) paste0(m, c(".joint", ".beta0", ".beta1"))
res_tab <- do.call(rbind, lapply(ns, function(n) {
  r <- res[res$n == n, ]
  data.frame(n = n, parameter = c("(beta0, beta1)", "beta0", "beta1"),
             alg1  = 100 * colMeans(r[, cols("alg1")]),
             alg2  = 100 * colMeans(r[, cols("alg2")]),
             alg2s = 100 * colMeans(r[, cols("alg2s")]),
             betel = 100 * colMeans(r[, cols("betel")]),
             gpc   = 100 * colMeans(r[, cols("gpc")], na.rm = TRUE),
             row.names = NULL)
}))
print(res_tab)

print(aggregate(cbind(eta1, eta2, eta2s, eta_gpc) ~ n, data = res, FUN = mean))
print(aggregate(cbind(alg1 = t_alg1 + t_betel, alg2 = t_alg2 + t_betel,
                      alg2s = t_alg2s, gpc = t_gpc) ~ n, data = res, FUN = mean))

