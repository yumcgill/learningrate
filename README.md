# Learning rate selection for generalized Bayesian posteriors by covariance matching

Code to reproduce the simulations in

Luo, Y. & Cacicedo Germano, E. ["Learning rate selection for generalized Bayesian posteriors by covariance matching."](https://arxiv.org/abs/2612.21191). 


The method chooses the learning rate $\eta$ of a generalized Bayesian (Gibbs) posterior by matching its covariance to a reference covariance, either the sandwich covariance of the risk minimizer or the posterior covariance from Bayesian exponentially tilted empirical likelihood (BETEL). The optimal learning rate has the closed form

$$\eta^* = \{\det \Sigma \, \det(n V_\theta)\}^{-1/d_\theta},$$

where $\Sigma$ is the reference covariance and $V_\theta$ the Hessian of the risk. Two algorithms estimate it:

- **Algorithm 1** recovers $V_\theta$ from a pilot run of the generalized posterior at $\eta^{(0)}$ and rescales: $\hat\eta^* = \eta^{(0)} \{\det \hat\Sigma_G(\eta^{(0)}) / \det \hat\Sigma\}^{1/d_\theta}$.
- **Algorithm 2** uses a kernel estimate $\hat V_\theta$ directly. With the sandwich reference this gives $\hat\eta^* = (\det \hat V_\theta / \det \hat W_\theta)^{1/d_\theta}$, with no posterior computation before the final run.

## Files

| File | Contents |
|---|---|
| `example1_qr.R` | Example 1, quantile regression: Algorithms 1 and 2 (BETEL reference), Algorithm 2 (sandwich reference), BETEL and GPC. |
| `example2_svm.R` | Example 2, linear support vector machine with high-leverage points : Algorithms 1 and 2 (BETEL reference), Algorithm 2 (sandwich reference), BETEL and GPC. |

## Notes

- All posteriors use a flat prior and random-walk Metropolis with a tuning run; see the Supplementary Material (Table S1) for the full settings.
- The GPC package uses the absolute loss $|y - x^\top\theta| = 2\rho_{0.5}(y - x^\top\theta)$, so its learning rate $w$ corresponds to $\eta = 2w$ on the check-loss scale; `example1_qr.R` reports $\eta$.
- In Example 2, coverage is assessed for the decision-boundary coefficients $(-\theta_0/\theta_2, -\theta_1/\theta_2)$ at the minimizer of the hinge risk, computed from a sample of $2 \times 10^5$ observations.
