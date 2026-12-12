# Example 1: quantile regression
library(quantreg) 
library(parallel) 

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

## one iteration for Algorithms 1&2 and BETEL
one_dataset <- function(n, seed) {
  set.seed(seed)
  d <- simulate(n); y <- d$y; X <- d$X; p <- ncol(X)
  fit <- rq(y ~ X - 1, tau = tau)
  th_hat <- coef(fit)

  # Estimates Hessian by the Powell kernel estimator
  u  <- residuals(fit)
  h  <- bw.nrd0(u)
  nV <- crossprod(X, X * dnorm(u / h)) / h
  
  ## BETEL 
  cov0 <- solve(nV)  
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

  # Algorithm 2
  t2 <- proc.time()[["elapsed"]]
  eta2 <- exp(-(logdet(Sigma_hat) + logdet(nV)) / p)
  draws2 <- sample_post(function(th) {-eta2 * check_loss_sum(th, y, X)}, th_hat, cov0)
  t_alg2 <- proc.time()[["elapsed"]] - t2

  c(n = n, eta1 = eta1, eta2 = eta2,
    alg1 = covers(draws1, truth), alg2 = covers(draws2, truth),
    betel = covers(draws_B, truth), t_alg1 = t_alg1, t_alg2 = t_alg2, t_betel = t_betel)
}

## Implementation
tau      <- 0.5
ns       <- c(200, 400, 500)
reps     <- 1000       
eta0     <- 1         
n_iter   <- 10000     
burn     <- 2000
n_cores  <- 8
truth    <- c(2, 1)
eta_true <- dnorm(0, 0, 2) / (tau * (1 - tau))   # asymptotic eta*

jobs <- expand.grid(rep = 1:reps, n = ns)
res <- mclapply(seq_len(nrow(jobs)),
                function(j) one_dataset(jobs$n[j], 1e4 * jobs$n[j] + jobs$rep[j]),
                mc.cores = n_cores)
res <- as.data.frame(do.call(rbind, res))
cols <- function(m) paste0(m, c(".joint", ".beta0", ".beta1"))
res_tab <- do.call(rbind, lapply(ns, function(n) {
  r <- res[res$n == n, ]
  data.frame(n = n, parameter = c("(beta0, beta1)", "beta0", "beta1"),
             alg1  = 100 * colMeans(r[, cols("alg1")]),
             alg2  = 100 * colMeans(r[, cols("alg2")]),
             betel = 100 * colMeans(r[, cols("betel")]),
             row.names = NULL)
}))
print(res_tab)
