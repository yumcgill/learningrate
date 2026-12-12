# Example 2: linear SVM (hinge loss) with leverage contamination.
# Learning rate selection by Algorithm 1 (pilot run) and Algorithm 2
# (Hessian of the empirical risk), with BETEL as the reference posterior,
# and coverage of 95% credible regions for the decision boundary
# (beta0, beta1) = (-theta0/theta2, -theta1/theta2).
#
# Covariances are matched on the theta scale (the scale of the posterior,
# p = 3); coverage is assessed on the boundary scale (p = 2).

library(parallel)   # mclapply(); on Windows set n_cores <- 1

## ---- Settings -------------------------------------------------------------
ns       <- c(200, 400, 500)
reps     <- 1000
eta0     <- 1            # pilot learning rate (Algorithm 1)
n_iter   <- 10000        # MCMC iterations per chain after the pilot
burn     <- 2000
level    <- 0.95
n_cores  <- 8
labels_from_perturbed_x <- TRUE   # see note in simulate()
target   <- "hinge"      # "hinge": hinge-risk minimizer; "latent": (0.25, 1.5)

## ---- Data -----------------------------------------------------------------
# Covariates X_i ~ N(0, I_2); a subset of size floor(0.06 n) is perturbed by
# delta_i ~ N(0, 36 I_2). Labels come from S_i = 0.25 + 1.5 x_1i - x_2i + eps_i,
# eps_i ~ N(0, 0.75^2). If labels_from_perturbed_x is TRUE, S_i uses the
# perturbed covariates (the order described in the paper); if FALSE, labels
# use the clean covariates and only the observed X is contaminated.
simulate <- function(n) {
  x <- matrix(rnorm(2 * n), n, 2)
  x_obs <- x
  idx <- sample.int(n, floor(0.06 * n))
  x_obs[idx, ] <- x_obs[idx, ] + matrix(rnorm(2 * length(idx), 0, 6), ncol = 2)
  xs <- if (labels_from_perturbed_x) x_obs else x
  s <- 0.25 + 1.5 * xs[, 1] - xs[, 2] + rnorm(n, 0, 0.75)
  list(y = ifelse(s >= 0, 1, -1), X = cbind(1, x_obs))
}

## ---- Hinge loss, its minimizer, and BETEL ---------------------------------
hinge_sum <- function(theta, y, X) sum(pmax(0, 1 - y * drop(X %*% theta)))

hinge_fit <- function(y, X) {
  start <- coef(suppressWarnings(glm((y + 1) / 2 ~ X - 1, family = binomial)))
  start[!is.finite(start)] <- 0
  best <- optim(start, hinge_sum, y = y, X = X, method = "Nelder-Mead",
                control = list(maxit = 5000, reltol = 1e-12))
  for (k in 1:3) {                       # restarts: the hinge risk is non-smooth
    best <- optim(best$par, hinge_sum, y = y, X = X, method = "Nelder-Mead",
                  control = list(maxit = 5000, reltol = 1e-12))
  }
  best$par
}

# Moment conditions: first-order condition of the hinge risk,
# E[ y X 1{y X^T theta < 1} ] = 0.
log_etel <- function(theta, y, X) {
  m <- y * drop(X %*% theta)
  g <- X * (y * (m < 1))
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

## ---- Matrix helpers -------------------------------------------------------
logdet <- function(A) sum(log(eigen(A, symmetric = TRUE, only.values = TRUE)$values))

## ---- Coverage of the decision boundary ------------------------------------
to_boundary <- function(theta) cbind(-theta[, 1] / theta[, 3], -theta[, 2] / theta[, 3])

covers <- function(draws_theta, truth) {
  b <- to_boundary(draws_theta)
  alpha <- 1 - level
  q <- apply(b, 2, quantile, probs = c(alpha / 2, 1 - alpha / 2))
  marg <- truth >= q[1, ] & truth <= q[2, ]
  # Joint coverage: both marginal 95% intervals contain their true values.
  joint <- all(marg)
  c(joint = unname(joint), beta0 = unname(marg[1]), beta1 = unname(marg[2]))
}

## ---- Inferential target ---------------------------------------------------
if (target == "hinge") {
  set.seed(1)
  big <- simulate(2e5)
  th_star <- hinge_fit(big$y, big$X)
  truth <- c(-th_star[1] / th_star[3], -th_star[2] / th_star[3])
} else {
  truth <- c(0.25, 1.5)
}
cat(sprintf("Target boundary: beta0 = %.3f, beta1 = %.3f (latent: 0.25, 1.5)\n",
            truth[1], truth[2]))

## ---- One dataset: both algorithms -----------------------------------------
one_dataset <- function(n, seed) {
  set.seed(seed)
  d <- simulate(n); y <- d$y; X <- d$X; p <- ncol(X)
  th_hat <- hinge_fit(y, X)

  # Algorithm 2 ingredient: Hessian of the summed hinge loss, n V_hat,
  # estimated by a kernel density of the margins at 1.
  m  <- y * drop(X %*% th_hat)
  h  <- bw.nrd0(m)
  nV <- crossprod(X, X * dnorm((1 - m) / h)) / h
  cov0 <- solve(nV)                     # starting proposal covariance

  t0 <- proc.time()[["elapsed"]]
  draws_B <- sample_post(function(th) log_etel(th, y, X), th_hat, cov0)
  Sigma_hat <- cov(draws_B)
  t_betel <- proc.time()[["elapsed"]] - t0

  # Algorithm 1: pilot run at eta0, rescaled by the geometric mean eigenvalue
  t1 <- proc.time()[["elapsed"]]
  SigmaG0 <- cov(sample_post(function(th) -eta0 * hinge_sum(th, y, X), th_hat, cov0))
  eta1 <- eta0 * exp((logdet(SigmaG0) - logdet(Sigma_hat)) / p)
  draws1 <- sample_post(function(th) -eta1 * hinge_sum(th, y, X), th_hat, cov0)
  t_alg1 <- proc.time()[["elapsed"]] - t1

  # Algorithm 2: closed form eta* = {det(Sigma_hat) det(n V_hat)}^{-1/p}
  t2 <- proc.time()[["elapsed"]]
  eta2 <- exp(-(logdet(Sigma_hat) + logdet(nV)) / p)
  draws2 <- sample_post(function(th) -eta2 * hinge_sum(th, y, X), th_hat, cov0)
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
write.csv(res, "example2_results.csv", row.names = FALSE)

## ---- Summary table: coverage (%) and mean time (s) -------------------------
tab <- do.call(rbind, lapply(ns, function(n) {
  r <- res[res$n == n, ]
  data.frame(n = n, parameter = c("(beta0, beta1)", "beta0", "beta1"),
             alg1 = 100 * colMeans(r[, c("alg1.joint", "alg1.beta0", "alg1.beta1")]),
             alg2 = 100 * colMeans(r[, c("alg2.joint", "alg2.beta0", "alg2.beta1")]),
             betel = 100 * colMeans(r[, c("betel.joint", "betel.beta0", "betel.beta1")]),
             row.names = NULL)
}))
print(tab, digits = 3)
cat(sprintf("Mean eta*: Algorithm 1 %.3f, Algorithm 2 %.3f\n",
            mean(res$eta1), mean(res$eta2)))
cat(sprintf("Mean time per dataset (s): Algorithm 1 %.2f, Algorithm 2 %.2f, BETEL %.2f\n",
            mean(res$t_alg1), mean(res$t_alg2), mean(res$t_betel)))
cat(sprintf("Datasets completed: %d of %d\n", nrow(res), nrow(jobs)))
> print(tab, digits = 3)
n      parameter alg1 alg2 betel
1 200 (beta0, beta1) 90.6 94.2  92.1
2 200          beta0 94.4 96.7  96.0
3 200          beta1 95.2 97.1  95.7
4 400 (beta0, beta1) 89.0 90.7  90.7
5 400          beta0 93.9 95.1  95.8
6 400          beta1 94.3 95.1  94.5
7 500 (beta0, beta1) 88.8 90.9  91.1
8 500          beta0 94.5 95.3  95.8
9 500          beta1 93.9 95.3  95.1
