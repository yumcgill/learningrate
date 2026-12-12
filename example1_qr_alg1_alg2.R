# Example 1: median regression with the check loss.
# Learning rate selection by Algorithm 1 (pilot run) and Algorithm 2
# (Hessian of the empirical risk), with BETEL as the reference posterior,
# and coverage of 95% credible regions for (beta0, beta1) = (2, 1).

library(quantreg)   # rq() for the quantile regression fit used in Algorithm 2
library(parallel)   # mclapply(); on Windows set n_cores <- 1

## ---- Settings -------------------------------------------------------------
tau      <- 0.5
ns       <- c(200, 400, 500)
reps     <- 1000
eta0     <- 1            # pilot learning rate (Algorithm 1)
n_iter   <- 10000        # MCMC iterations per chain after the pilot
burn     <- 2000
level    <- 0.95
n_cores  <- 8
truth    <- c(2, 1)
eta_true <- dnorm(0, 0, 2) / (tau * (1 - tau))   # asymptotic eta* = sqrt(2/pi)

## ---- Data: y = 2 + (x - 2) + e, x ~ chi^2_2, e ~ N(0, 2^2) ----------------
simulate <- function(n) {
  x <- rchisq(n, df = 2)
  list(y = 2 + (x - 2) + rnorm(n, 0, 2), X = cbind(1, x - 2))
}

## ---- Check loss and BETEL --------------------------------------------------
check_loss_sum <- function(theta, y, X) {
  u <- y - drop(X %*% theta)
  sum(u * (tau - (u < 0)))
}

# Moment conditions: E[ X {tau - 1(y < X^T theta)} ] = 0.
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
    step <- tryCatch(solve(H, grad), error = function(e) NULL)
    if (is.null(step)) return(-Inf)
    lam <- lam - step
    if (sqrt(sum(lam^2)) > 1e3) return(-Inf)
  }
  if (!converged) return(-Inf)
  a <- drop(g %*% lam); mx <- max(a)
  sum(a - (mx + log(sum(exp(a - mx)))))
}

## ---- Random-walk Metropolis with a pilot run to tune the proposal ---------
rwm <- function(logpost, init, prop_cov, iters) {
  p <- length(init)
  L <- t(chol(prop_cov * 2.38^2 / p))
  th <- init; lp <- logpost(th)
  out <- matrix(NA_real_, iters, p)
  for (i in 1:iters) {
    prop <- th + drop(L %*% rnorm(p))
    lpp <- logpost(prop)
    if (log(runif(1)) < lpp - lp) { th <- prop; lp <- lpp }
    out[i, ] <- th
  }
  out
}

sample_post <- function(logpost, init, cov0) {
  pilot <- rwm(logpost, init, cov0, 3000)[-(1:1000), ]
  draws <- rwm(logpost, pilot[nrow(pilot), ], cov(pilot), n_iter)
  draws[-(1:burn), ]
}

## ---- Matrix helper ----------------------------------------------------------
logdet <- function(A) sum(log(eigen(A, symmetric = TRUE, only.values = TRUE)$values))

## ---- Coverage ---------------------------------------------------------------
covers <- function(draws, truth) {
  alpha <- 1 - level
  q <- apply(draws, 2, quantile, probs = c(alpha / 2, 1 - alpha / 2))
  marg <- truth >= q[1, ] & truth <= q[2, ]
  # Joint coverage: both marginal 95% intervals contain their true values.
  joint <- all(marg)
  c(joint = unname(joint), beta0 = unname(marg[1]), beta1 = unname(marg[2]))
}

## ---- One dataset: both algorithms -----------------------------------------
one_dataset <- function(n, seed) {
  set.seed(seed)
  d <- simulate(n); y <- d$y; X <- d$X; p <- ncol(X)
  fit <- rq(y ~ X - 1, tau = tau)
  th_hat <- coef(fit)

  # Algorithm 2 ingredient: Hessian of the summed check loss, n V_hat,
  # by the Powell kernel estimator at the quantile regression fit.
  u  <- residuals(fit)
  h  <- bw.nrd0(u)
  nV <- crossprod(X, X * dnorm(u / h)) / h
  cov0 <- solve(nV)                      # starting proposal covariance

  t0 <- proc.time()[["elapsed"]]
  draws_B <- sample_post(function(th) log_etel(th, y, X), th_hat, cov0)
  Sigma_hat <- cov(draws_B)
  t_betel <- proc.time()[["elapsed"]] - t0

  # Algorithm 1: pilot run at eta0, rescaled by the geometric mean eigenvalue
  t1 <- proc.time()[["elapsed"]]
  SigmaG0 <- cov(sample_post(function(th) -eta0 * check_loss_sum(th, y, X), th_hat, cov0))
  eta1 <- eta0 * exp((logdet(SigmaG0) - logdet(Sigma_hat)) / p)
  draws1 <- sample_post(function(th) -eta1 * check_loss_sum(th, y, X), th_hat, cov0)
  t_alg1 <- proc.time()[["elapsed"]] - t1

  # Algorithm 2: closed form eta* = {det(Sigma_hat) det(n V_hat)}^{-1/p}
  t2 <- proc.time()[["elapsed"]]
  eta2 <- exp(-(logdet(Sigma_hat) + logdet(nV)) / p)
  draws2 <- sample_post(function(th) -eta2 * check_loss_sum(th, y, X), th_hat, cov0)
  t_alg2 <- proc.time()[["elapsed"]] - t2

  c(n = n, eta1 = eta1, eta2 = eta2,
    alg1 = covers(draws1, truth), alg2 = covers(draws2, truth),
    betel = covers(draws_B, truth),
    t_alg1 = t_alg1, t_alg2 = t_alg2, t_betel = t_betel)
}

## ---- Run ------------------------------------------------------------------
jobs <- expand.grid(rep = 1:reps, n = ns)
res <- mclapply(seq_len(nrow(jobs)),
                function(j) tryCatch(one_dataset(jobs$n[j], 1e4 * jobs$n[j] + jobs$rep[j]),
                                     error = function(e) NULL),
                mc.cores = n_cores)
res <- as.data.frame(do.call(rbind, res))
write.csv(res, "example1_results.csv", row.names = FALSE)

## ---- Summary table: coverage (%) and mean time (s) -------------------------
cols <- function(m) paste0(m, c(".joint", ".beta0", ".beta1"))
tab <- do.call(rbind, lapply(ns, function(n) {
  r <- res[res$n == n, ]
  data.frame(n = n, parameter = c("(beta0, beta1)", "beta0", "beta1"),
             alg1  = 100 * colMeans(r[, cols("alg1")]),
             alg2  = 100 * colMeans(r[, cols("alg2")]),
             betel = 100 * colMeans(r[, cols("betel")]),
             row.names = NULL)
}))
print(tab, digits = 3)
cat(sprintf("Mean eta*: Algorithm 1 %.3f, Algorithm 2 %.3f (asymptotic %.3f)\n",
            mean(res$eta1), mean(res$eta2), eta_true))
cat(sprintf("Mean time per dataset (s): Algorithm 1 %.2f, Algorithm 2 %.2f, BETEL %.2f\n",
            mean(res$t_alg1), mean(res$t_alg2), mean(res$t_betel)))
cat(sprintf("Datasets completed: %d of %d\n", nrow(res), nrow(jobs)))
