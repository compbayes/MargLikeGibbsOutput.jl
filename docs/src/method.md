# Method

This page summarizes the estimator in Chib (1995) and how the package computes it.

## The marginal likelihood identity

Let ``f(y \mid \theta)`` be the likelihood and ``\pi(\theta)`` the prior density. The
marginal likelihood ``m(y)`` is the normalizing constant of the posterior density, so

```math
m(y) = \frac{f(y \mid \theta)\, \pi(\theta)}{\pi(\theta \mid y)}
```

for any ``\theta``. The likelihood and the prior are easy to evaluate at a given point
``\theta^*``, which leaves the posterior ordinate ``\pi(\theta^* \mid y)``. With an
estimate ``\hat\pi(\theta^* \mid y)`` of it, the estimate of the marginal likelihood is

```math
\ln \hat m(y) = \ln f(y \mid \theta^*) + \ln \pi(\theta^*) - \ln \hat\pi(\theta^* \mid y).
```

## The posterior ordinate

Suppose the Gibbs sampler has the parameter blocks ``\theta_1, \dots, \theta_B`` and
possibly latent data ``z``. The posterior ordinate factors as

```math
\pi(\theta^* \mid y) = \prod_{r=1}^B \pi(\theta_r^* \mid y, \theta_1^*, \dots, \theta_{r-1}^*),
```

and each factor is an integral of the full conditional density of block ``r`` over the
blocks that come after it and the latent data,

```math
\pi(\theta_r^* \mid y, \theta_{<r}^*) =
\int \pi(\theta_r^* \mid y, \theta_{<r}^*, \theta_{>r}, z)\,
     \pi(\theta_{>r}, z \mid y, \theta_{<r}^*)\, d\theta_{>r}\, dz.
```

The first density in the integrand is known in closed form, since it is one of the full
conditionals of the Gibbs sampler. The second is the distribution of a *reduced* Gibbs
run: the same sampler, but with the blocks ``\theta_1, \dots, \theta_{r-1}`` held fixed
at ``\theta^*``. The factor is therefore estimated by the average

```math
\hat\pi(\theta_r^* \mid y, \theta_{<r}^*) =
\frac{1}{G} \sum_{g=1}^G \pi\big(\theta_r^* \mid y, \theta_{<r}^*, \theta_{>r}^{(g)}, z^{(g)}\big)
```

over the draws from that run. For ``r = 1`` no block is fixed, and the run is the
ordinary Gibbs sampler.

This is why the full conditionals are all that is needed. In the package, a reduced run
is a call to the same [`gibbs`](@ref) function with the full conditionals of the fixed
blocks left out, and a full conditional that returns a distribution serves both to draw
the block and to evaluate its density at ``\theta_r^*``.

[`chib`](@ref) makes the following runs, each with `ndraws` draws after `burnin`:

1. A run of the full sampler to choose ``\theta^*``. It is skipped if ``\theta^*`` is given.
2. One run for each block ``r = 1, \dots, B``, with the blocks before ``r`` fixed.

The run for the last block is skipped in models without latent data. There is then
nothing left to integrate over, and the full conditional of ``\theta_B`` is the exact
ordinate.

!!! note
    The paper uses the draws from the first run both to choose ``\theta^*`` and to
    estimate the first ordinate, which requires storing the draws of the latent data.
    The package makes a separate run for the first ordinate instead, and stores only the
    parameter blocks.

## Latent data

Latent data are never integrated out analytically. They are redrawn in every run,
conditional on the blocks that are fixed in that run, and the average above integrates
over them. The draws of ``z`` from one run cannot be reused in another, because they
come from different distributions: ``z \mid y`` in the first run but
``z \mid y, \theta_1^*`` in the second.

The likelihood ``f(y \mid \theta^*)`` in the identity must not depend on the latent
data, so the log-likelihood that you supply is the one with ``z`` integrated out.

## Numerical standard error

Let ``h^{(g)}`` be the vector with the ``B`` full conditional densities at draw ``g``,
so that the estimated ordinates are the elements of
``\hat h = G^{-1} \sum_g h^{(g)}``. The log posterior ordinate is ``\sum_r \ln \hat h_r``,
so by the delta method its error is

```math
\sum_r \frac{\hat h_r - h_r}{h_r} = \frac{1}{G} \sum_g u^{(g)} - B,
\qquad u^{(g)} = a' h^{(g)}, \quad a = (1/h_1, \dots, 1/h_B)',
```

and the error of ``\ln \hat m(y)`` is minus that. The numerical standard error is therefore
the standard error of the mean of the ``u^{(g)}``, with ``a`` estimated by
``(1/\hat h_1, \dots, 1/\hat h_B)'``. The ``u^{(g)}`` are stored as `errorterms` in the
[`ChibEstimate`](@ref). The draws are autocorrelated, so the standard error is
``\sqrt{2\pi S_u(0)/G}``, where ``S_u(0)`` is the spectral density of the ``u^{(g)}`` at
frequency zero. This is the paper's ``\sqrt{a'\, \widehat{\text{var}}(\hat h)\, a}``,
computed from one series instead of the ``B \times B`` matrix: for a fixed ``a``, the spectral
density of ``u^{(g)} = a' h^{(g)}`` is ``a' S_h(0)\, a``, so only a univariate spectral density
is needed. (For the Newey-West estimator the two computations are identical.)

By default, ``2\pi S_u(0)`` comes from an autoregression fitted by Yule-Walker, with the
order chosen by AIC up to ``\lfloor 10 \log_{10} G \rfloor``, as `spectrum0.ar` in the R
package coda. An integer `lags` gives the Newey-West estimator of the paper instead,

```math
2\pi \hat S_u(0) = \gamma_0 + 2 \sum_{s=1}^q \left(1 - \frac{s}{q+1}\right) \gamma_s,
\qquad
\gamma_s = \frac{1}{G} \sum_{g=s+1}^G (u^{(g)} - \bar u)(u^{(g-s)} - \bar u),
```

with ``q`` the keyword `lags`; the paper uses ``q = 10``. With a fixed number of lags, it
leaves out the autocorrelation beyond lag ``q`` and downweights the rest, so it understates
the standard error of a slowly mixing sampler. In a regression with two covariates whose
correlation is 0.97, the mean NSE was 0.83 of the actual standard deviation with 10 lags,
and 0.99 with the autoregression. (The paper's expression for the lag-``s`` autocovariance
matrix ``\Omega_s``, on page 1316, has ``h^{(g)}`` in both factors, which is a typo: the
second factor should be ``h^{(g-s)}``.)

The standard error measures the variation of the estimate over repeated simulations
with ``\theta^*`` fixed.

### Estimates from common random numbers

A difference of log marginal likelihoods for heavily overlapping data, such as
``\ln \hat m(y) - \ln \hat m(y_{1:t})``, is much more accurate if both runs start from the
same random number state. Their errors are then positively correlated and largely cancel,
but their standard errors no longer add in quadrature. [`pairednse`](@ref) gives the
numerical standard error of any linear combination ``\sum_k c_k \ln \hat m_k`` of such
estimates. Draw ``g`` of each run used the same random numbers, so the draws come in pairs,
as in a paired comparison of two means: the combination is formed draw by draw,
``\sum_k c_k u_k^{(g)}``, and its standard error is that of the mean of this one series.

This needs the runs to stay in step. A rejection sampler can take more random numbers in
one run than in another, after which draw ``g`` of one run lines up with draw ``g + s`` of
the other. A correlation at such a long lag is missed, and the standard error is too large,
up to that of independent runs.

## When the sampler does not mix

The estimator assumes that the Gibbs sampler explores the whole posterior. If the
posterior has several modes and the sampler visits only some of them, the posterior
ordinate is overestimated and the marginal likelihood underestimated, and the numerical
standard error gives no warning. The standard case is label switching in mixture
models, where the posterior has ``d!`` identical modes; see Neal (1999) and the examples
on [Finite mixture models](@ref) and the [Markov switching model](@ref).

## References

- Chib, S. (1995). Marginal Likelihood from the Gibbs Output. *Journal of the American
  Statistical Association*, 90(432), 1313-1321.
- Neal, R. M. (1999). Erroneous Results in "Marginal Likelihood from the Gibbs Output".
  Unpublished note, University of Toronto.
