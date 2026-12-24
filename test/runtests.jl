using MargLikeGibbsOutput
using Distributions, LinearAlgebra, Random, Statistics, Test

@testset "MargLikeGibbsOutput" begin

    @testset "one block: the ordinate is exact" begin
        # yᵢ ~ N(μ, 1) with μ ~ N(0, 1/κ)
        rng = Xoshiro(1)
        y, κ = randn(rng, 20) .+ 1, 0.5
        model = GibbsModel(
            conditionals = (μ = (state, y, κ) -> Normal(sum(y) / (length(y) + κ), 1 / sqrt(length(y) + κ)),),
            loglik = (θ, y) -> sum(logpdf.(Normal(θ.μ, 1), y)),
            logprior = (θ, κ) -> logpdf(Normal(0, 1 / sqrt(κ)), θ.μ),
        )
        estimate = chib(rng, model, y, κ, (μ = 0.0,); ndraws = 100, burnin = 10)
        @test estimate.logmarglik ≈ logpdf(MvNormal(zeros(20), I + fill(1 / κ, 20, 20)), y)
        @test estimate.nse < 1e-12
    end

    @testset "three blocks: conjugate regression" begin
        # y ~ N(x₁β₁ + x₂β₂, σ²I) with βⱼ|σ² ~ N(0, σ²/κ) and σ² ~ IG(a, b)
        rng = Xoshiro(2)
        n = 30
        x₁, x₂ = randn(rng, n), randn(rng, n)
        data = (; x₁, x₂, y = x₁ - 0.5x₂ + randn(rng, n))
        prior = (κ = 2.0, a = 3.0, b = 2.0)

        β_conditional(x, residual, σ², κ) = Normal(dot(x, residual) / (dot(x, x) + κ), sqrt(σ² / (dot(x, x) + κ)))
        residuals(θ, data) = data.y - data.x₁ * θ.β₁ - data.x₂ * θ.β₂
        model = GibbsModel(
            conditionals = (
                β₁ = (s, data, prior) -> β_conditional(data.x₁, data.y - data.x₂ * s.β₂, s.σ², prior.κ),
                β₂ = (s, data, prior) -> β_conditional(data.x₂, data.y - data.x₁ * s.β₁, s.σ², prior.κ),
                σ² = (s, data, prior) -> InverseGamma(prior.a + (n + 2) / 2,
                    prior.b + (sum(abs2, residuals(s, data)) + prior.κ * (s.β₁^2 + s.β₂^2)) / 2),
            ),
            loglik = (θ, data) -> logpdf(MvNormal(zeros(n), θ.σ² * I), residuals(θ, data)),
            logprior = (θ, prior) -> sum(logpdf.(Normal(0, sqrt(θ.σ² / prior.κ)), (θ.β₁, θ.β₂))) +
                logpdf(InverseGamma(prior.a, prior.b), θ.σ²),
        )
        X = [x₁ x₂]
        exact = logpdf(MvTDist(2prior.a, zeros(n), Matrix(prior.b / prior.a * (I + X * X' / prior.κ))), data.y)

        init = (β₁ = 0.0, β₂ = 0.0, σ² = 1.0)
        estimate = chib(rng, model, data, prior, init)
        @test 0 < estimate.nse < 0.05
        @test abs(estimate.logmarglik - exact) < 4 * estimate.nse
        @test sum(estimate.logordinates) ≈ estimate.loglik + estimate.logprior - estimate.logmarglik
        @test keys(estimate.θstar) == (:β₁, :β₂, :σ²)

        # The identity holds at any point, given as a function of the draws or directly
        atmode = chib(rng, model, data, prior, init; θstar = posteriormode)
        @test abs(atmode.logmarglik - exact) < 4 * atmode.nse
        θstar = (β₁ = 0.8, β₂ = -0.3, σ² = 1.2)
        fixed = chib(rng, model, data, prior, init; θstar)
        @test fixed.θstar == θstar
        @test abs(fixed.logmarglik - exact) < 4 * fixed.nse

        draws = gibbs(rng, model, data, prior, init; ndraws = 500, burnin = 100)
        @test length(draws) == 500
        @test posteriormean(draws, nothing).β₁ ≈ sum(d.β₁ for d in draws) / 500
    end

    @testset "pairednse: estimates from common random numbers" begin
        # y ~ N(x₁β₁ + x₂β₂, I) with βⱼ ~ N(0, 1/κ): two normal blocks, so the runs for the
        # full and the training data take the same random numbers and stay in step
        rng = Xoshiro(3)
        n = 30
        data = (x₁ = randn(rng, n), x₂ = randn(rng, n))
        data = (; data..., y = data.x₁ - 0.5data.x₂ + randn(rng, n))
        β_conditional(x, residual, κ) = Normal(dot(x, residual) / (dot(x, x) + κ), 1 / sqrt(dot(x, x) + κ))
        model = GibbsModel(
            conditionals = (
                β₁ = (s, data, κ) -> β_conditional(data.x₁, data.y - data.x₂ * s.β₂, κ),
                β₂ = (s, data, κ) -> β_conditional(data.x₂, data.y - data.x₁ * s.β₁, κ),
            ),
            loglik = (θ, data) -> sum(logpdf.(Normal.(data.x₁ * θ.β₁ + data.x₂ * θ.β₂, 1), data.y)),
            logprior = (θ, κ) -> logpdf(Normal(0, 1 / sqrt(κ)), θ.β₁) + logpdf(Normal(0, 1 / sqrt(κ)), θ.β₂),
        )
        training = map(x -> x[1:29], data)  # CRN pays off when the overlap is large
        init = (β₁ = 0.0, β₂ = 0.0)
        # Both runs are evaluated at the same point. With a point of their own, the conditional
        # densities at the two points can respond to the shared draws in opposite directions.
        θstar = chib(Xoshiro(0), model, data, 2.0, init).θstar
        pair(seed) = [chib(Xoshiro(seed), model, d, 2.0, init; ndraws = 500, burnin = 100, θstar)
                      for d in (data, training)]

        full, train = pair(1)
        @test pairednse([1], [full]) ≈ full.nse
        @test length(full.errorterms) == 500
        @test isnothing(full.lags)

        # The paired NSE matches the spread of the differences, and is below the NSE that the
        # same estimates would have from independent runs (about 1.5 times as large here)
        pairs = pair.(1:300)
        differences = [f.logmarglik - t.logmarglik for (f, t) in pairs]
        paired = sqrt(mean(pairednse([1, -1], p)^2 for p in pairs))
        independent = sqrt(mean(f.nse^2 + t.nse^2 for (f, t) in pairs))
        @test paired ≈ std(differences) rtol = 0.15
        @test paired < 0.8 * independent

        @test_throws ArgumentError pairednse([1], [full, train])
        short = chib(Xoshiro(1), model, training, 2.0, init; ndraws = 400, burnin = 100)
        @test_throws ArgumentError pairednse([1, -1], [full, short])
        lagged = chib(Xoshiro(1), model, training, 2.0, init; ndraws = 500, burnin = 100, lags = 20)
        @test_throws ArgumentError pairednse([1, -1], [full, lagged])
    end

    @testset "spectral density at frequency zero" begin
        rng = Xoshiro(7)
        iid = randn(rng, 100_000)
        @test MargLikeGibbsOutput.arspectrum0(iid) ≈ 1 atol = 0.05
        @test MargLikeGibbsOutput.longrunvariance(iid, 10) ≈ 1 atol = 0.05
        # AR(1) with φ = 0.9 and unit innovations: 2πS(0) = 1/(1 − φ)² = 100
        ar1 = zeros(100_000)
        for t in 2:length(ar1)
            ar1[t] = 0.9 * ar1[t-1] + randn(rng)
        end
        @test MargLikeGibbsOutput.arspectrum0(ar1) ≈ 100 rtol = 0.15
        @test MargLikeGibbsOutput.longrunvariance(ar1, 10) < 50   # ten lags are far too few
        @test MargLikeGibbsOutput.arspectrum0(fill(2.0, 10)) == 0
    end

    @testset "NSE of a slowly mixing sampler" begin
        # Two strongly correlated covariates make the Gibbs sampler for β₁ and β₂ mix slowly
        rng = Xoshiro(4)
        n, ρ = 50, 0.97
        x₁ = randn(rng, n)
        x₂ = ρ * x₁ + sqrt(1 - ρ^2) * randn(rng, n)
        data = (; x₁, x₂, y = x₁ + x₂ + randn(rng, n))
        β_conditional(x, residual, κ) = Normal(dot(x, residual) / (dot(x, x) + κ), 1 / sqrt(dot(x, x) + κ))
        model = GibbsModel(
            conditionals = (
                β₁ = (s, data, κ) -> β_conditional(data.x₁, data.y - data.x₂ * s.β₂, κ),
                β₂ = (s, data, κ) -> β_conditional(data.x₂, data.y - data.x₁ * s.β₁, κ),
            ),
            loglik = (θ, data) -> sum(logpdf.(Normal.(data.x₁ * θ.β₁ + data.x₂ * θ.β₂, 1), data.y)),
            logprior = (θ, κ) -> logpdf(Normal(0, 1 / sqrt(κ)), θ.β₁) + logpdf(Normal(0, 1 / sqrt(κ)), θ.β₂),
        )
        init = (β₁ = 0.0, β₂ = 0.0)
        θstar = chib(Xoshiro(0), model, data, 1.0, init; ndraws = 50_000).θstar
        estimates = [chib(Xoshiro(s), model, data, 1.0, init; ndraws = 2000, burnin = 200, θstar)
                     for s in 1:300]
        sd = std(e.logmarglik for e in estimates)
        # The autoregression gets the NSE right (measured: 0.99 of the sd), and Newey-West with
        # the paper's 10 lags understates it (0.83)
        @test mean(e.nse for e in estimates) ≈ sd rtol = 0.15
        newey = [sqrt(MargLikeGibbsOutput.longrunvariance(e.errorterms, 10) / 2000) for e in estimates]
        @test mean(newey) < 0.9 * sd
    end

    @testset "latent data: probit regression of Chib (1995), Table 2" begin
        include(joinpath(@__DIR__, "..", "examples", "nodal.jl"))
        @test all(abs(estimate.logmarglik - chib1995) < 0.06 for (estimate, chib1995) in results)
        @test all(0 < estimate.nse < 0.03 for (estimate, _) in results)
    end
end
