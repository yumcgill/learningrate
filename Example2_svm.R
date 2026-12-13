# Example 2: linear SVM (hinge loss) with leverage contamination.
library(parallel)  

## Functions
## function to simulate data 
simulate <- function(n) {
  x <- matrix(rnorm(2 * n), n, 2)
  x_obs <- x
  idx <- sample.int(n, floor(0.06 * n))
  x_obs[idx, ] <- x_obs[idx, ] + matrix(rnorm(2 * length(idx), 0, 6), ncol = 2)
  xs <-  x_obs 
  s <- 0.25 + 1.5 * xs[, 1] - xs[, 2] + rnorm(n, 0, 0.75)
  list(y = ifelse(s >= 0, 1, -1), X = cbind(1, x_obs))
}

## Hinge loss 
hinge_sum <- function(theta, y, X) sum(pmax(0, 1 - y * drop(X %*% theta)))

## Hinge loss minimizer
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

## Moment condition for BETEL and function to get ETEL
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

## Coverage of the decision boundary (reparametrization)
to_boundary <- function(theta) cbind(-theta[, 1] / theta[, 3], -theta[, 2] / theta[, 3])

## function to calculate the coverage with posterior draws
covers <- function(draws_theta, truth) {
  b <- to_boundary(draws_theta)
  alpha <- 0.05
  q <- apply(b, 2, quantile, probs = c(alpha / 2, 1 - alpha / 2))
  marg <- truth >= q[1, ] & truth <= q[2, ]
  joint <- all(marg)
  c(joint = unname(joint), beta0 = unname(marg[1]), beta1 = unname(marg[2]))
}

### GPC run for hinge loss 
gpc_eta <- function(y, X, th_hat, nV) {
  n <- length(y)
  alpha <- 0.05
  boot_idx <- replicate(B_gpc, sample.int(n, n, replace = TRUE))
  th_boot  <- t(apply(boot_idx, 2, function(id) hinge_fit(y[id], X[id, ])))
  b1_hat   <- -th_hat[2] / th_hat[3]           # boundary slope from the observed data
  
  eta <- gpc_w0; t <- 1
  repeat {
    prop_cov <- solve(eta * nV)                
    cover <- vapply(seq_len(B_gpc), function(b) {
      id <- boot_idx[, b]
      dr <- rwm(function(th) -eta * hinge_sum(th, y[id], X[id, ]),
                th_boot[b, ], prop_cov, M_gpc + 100)[-(1:100), ]
      b1 <- -dr[, 2] / dr[, 3]                  
      q  <- quantile(b1, c(alpha / 2, 1 - alpha / 2))
      q[1] < b1_hat && b1_hat < q[2]           
    }, logical(1))
    diff <- mean(cover) - (1 - alpha)
    if ((abs(diff) <= eps_gpc && diff >= 0) || t > max_t_gpc) break
    t <- t + 1
    eta <- max(eta + (1 + t)^(-0.51) * diff, 0.1)
  }
  c(eta = eta, iterations = t, diff = diff)
}


## Inferential target
target   <- "hinge"  
if (target == "hinge") {
  set.seed(1)
  big <- simulate(2e5)
  th_star <- hinge_fit(big$y, big$X)
  truth <- c(-th_star[1] / th_star[3], -th_star[2] / th_star[3])
} else {
  truth <- c(0.25, 1.5)
}

## one iteration for Algorithms 1&2 and BETEL
one_dataset <- function(n, seed) {
  set.seed(seed)
  d <- simulate(n); y <- d$y; X <- d$X; p <- ncol(X)
  th_hat <- hinge_fit(y, X)

  # Estimates Hessian by the Powell kernel estimator
  m  <- y * drop(X %*% th_hat)
  h  <- bw.nrd0(m)
  nV <- crossprod(X, X * dnorm((1 - m) / h)) / h
  
  
  cov0 <- solve(nV)           
  ## BETEL
  t0 <- proc.time()[["elapsed"]]
  draws_B <- sample_post(function(th) log_etel(th, y, X), th_hat, cov0)
  Sigma_hat <- cov(draws_B)
  t_betel <- proc.time()[["elapsed"]] - t0

  # Algorithm 1
  ##run Gibbs posterior with eta0 
  t1 <- proc.time()[["elapsed"]]
  SigmaG0 <- cov(sample_post(function(th) {-eta0 * hinge_sum(th, y, X)}, th_hat, cov0))
  eta1 <- eta0 * exp((logdet(SigmaG0) - logdet(Sigma_hat)) / p)
  draws1 <- sample_post(function(th) {-eta1 * hinge_sum(th, y, X)}, th_hat, cov0)
  t_alg1 <- proc.time()[["elapsed"]] - t1

  # Algorithm 2 with BETEL
  t2 <- proc.time()[["elapsed"]]
  eta2 <- exp(-(logdet(Sigma_hat) + logdet(nV)) / p)
  draws2 <- sample_post(function(th) {-eta2 * hinge_sum(th, y, X)}, th_hat, cov0)
  t_alg2 <- proc.time()[["elapsed"]] - t2
  
  
  # GPC
  t3 <- proc.time()[["elapsed"]]
  g <- gpc_eta(y, X, th_hat, nV)
  draws_gpc <- sample_post(function(th) -g[["eta"]] * hinge_sum(th, y, X), th_hat, cov0)
  t_gpc <- proc.time()[["elapsed"]] - t3
  cov_gpc <- covers(draws_gpc, truth)
  
  # Algorithm 2 with the sandwich reference
  t4 <- proc.time()[["elapsed"]]
  nW <- crossprod(X * (y * (m < 1)))            # scores of the hinge loss at th_hat
  eta2s <- exp((logdet(nV) - logdet(nW)) / p)
  draws2s <- sample_post(function(th) -eta2s * hinge_sum(th, y, X), th_hat, cov0)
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
ns       <- c(200,500,1000)
reps     <- 500   
eta0     <- 1           
n_iter   <- 10000        
burn     <- 2000
n_cores  <- 8

## GPC settings (as in the GPC package)
B_gpc      <- 200        # bootstrap samples
M_gpc      <- 2000       # posterior draws per bootstrap sample
gpc_w0     <- 0.5        # starting learning rate
eps_gpc    <- 0.01       # tolerance on coverage
max_t_gpc  <- 16         # maximum number of updates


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

