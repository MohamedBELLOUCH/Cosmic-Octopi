"""Reward dynamics and path likelihoods for the calibration sweep."""

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import exprel

from .protocol import OU_NAMES, RewardProcess


PV_NAMES = ("competition_rate", "carrying_capacity", "relative_volatility")
PV_TARGETS = ("first_episode_return", "log_competition_rate", "log_carrying_capacity", "log_relative_volatility")
PV_BOUNDS = dict(zip(PV_NAMES, ([1e-9, 2.0], [1e-3, 10000.0], [1e-7, 5.0]), strict=True))


def named_parameter_bounds(cal):
    if cal.get("process_id", "ou") == "peral_verhulst":
        return cal.get("peral_verhulst_fit_bounds", PV_BOUNDS)
    if cal.get("process_id") == "cir" and "cir_fit_bounds" in cal:
        return cal["cir_fit_bounds"]
    return cal["ou_fit_bounds"]


def parameter_bounds(cal):
    bounds = named_parameter_bounds(cal)
    names = PV_NAMES if cal.get("process_id") == "peral_verhulst" else OU_NAMES
    return np.asarray([bounds[name] for name in names], dtype=float)


def _ozaki_logpdf(increments, coordinate, drift, slope, vol, log_jacobian):
    mean_increment = drift * exprel(slope)
    variance = vol**2 * exprel(2.0 * np.log1p(mean_increment / coordinate))
    return log_jacobian - 0.5 * (np.log(2 * np.pi * variance)
                                 + (increments - mean_increment)**2 / variance)


def _maximize_likelihood(log_density, guess, bounds, transitions):
    def objective(log_params):
        with np.errstate(all="ignore"):
            loss = -np.mean(log_density(np.exp(log_params)))
        return float(loss) if np.isfinite(loss) else 1e30

    fit = minimize(objective, np.log(guess), method="L-BFGS-B", bounds=np.log(bounds),
                   options={"ftol": 1e-11, "maxiter": 300})
    likelihood = -fit.fun * transitions
    return np.exp(fit.x), float(likelihood), bool(fit.success and fit.fun < 1e30)


def fit_approximate_path(path, bounds, process, scheme):
    """Maximize a one-episode transition likelihood. All estimates are in the native SDE parameters."""
    from pymle.core.TransitionDensity import KesslerDensity
    from pymle.models import OrnsteinUhlenbeck, PeralVerhulst

    positive = process == "peral_verhulst"
    if positive and np.any(path <= 0):
        raise ValueError("Peral-Verhulst requires strictly positive episode returns")
    x = path[:-1]
    log_path = np.log(path) if positive else path
    increments = np.diff(log_path)
    centered = x - x.mean()
    spread = np.dot(centered, centered)
    fallback = 1.0 / (len(path) * (x.mean() if positive else 1.0))
    rate = -np.dot(centered, increments - increments.mean()) / spread if spread > 0 else fallback
    rate = np.clip(rate if rate > 0 else fallback, *bounds[0])
    sigma = np.clip(np.std(increments + rate * centered), *bounds[2])
    level = x.mean() + (increments.mean() + (0.5 * sigma**2 if positive else 0.0)) / rate
    guess = np.clip([rate, level, sigma], bounds[:, 0], bounds[:, 1])

    if scheme == "kessler_mle":
        model = PeralVerhulst() if positive else OrnsteinUhlenbeck()
        density = KesslerDensity(model)

        def log_density(params):
            model.params = params
            return np.log(density(x0=x, xt=path[1:], t0=0.0, dt=1.0))
    elif scheme == "ozaki_mle":
        # The Ozaki variance in JSS 113(4), section 3.3, uses the ratio E[Y_next]/Y.
        # Choose a positive coordinate origin when necessary. Increments and the SDE drift
        # retain their original units. The log transform for Peral-Verhulst has constant noise.
        y = log_path[:-1]
        minimum = float(y.min())
        origin = minimum - 1.0 if minimum <= 0 else 0.0
        coordinate = y - origin
        log_jacobian = -log_path[1:] if positive else 0.0

        def log_density(params):
            kappa, mu, vol = params
            drift = kappa * (mu - x)
            slope = -kappa
            if positive:
                drift = drift - 0.5 * vol**2
                slope = -kappa * x
            return _ozaki_logpdf(increments, coordinate, drift, slope, vol, log_jacobian)
    else:
        raise ValueError(f"Unknown approximate fitting scheme {scheme!r}")

    return _maximize_likelihood(log_density, guess, bounds, len(x))


def _cir_transition(rate, level, vol):
    """Return decay, scale and degrees of freedom for one episode."""
    return np.exp(-rate), 0.25 * vol**2 * exprel(-rate), 4.0 * rate * level / vol**2


def fit_cir_path(path, bounds, scheme):
    """Fit dX = rate (level - X) dt + vol sqrt(X) dW to original episode returns."""
    if np.any(path <= 0):
        raise ValueError("CIR calibration requires strictly positive episode returns")
    x, following = path[:-1], path[1:]
    increments = following - x
    centered = x - x.mean()
    spread = np.dot(centered, centered)
    fraction = -np.dot(centered, increments - increments.mean()) / spread if spread > 0 else 0.0
    rate = 1.0 / len(path)
    if fraction > 0:
        fraction = min(fraction, -np.expm1(-bounds[0, 1]))
        rate = -np.log1p(-fraction)
    rate = np.clip(rate, *bounds[0])
    fraction = -np.expm1(-rate)
    level = np.clip(x.mean() + increments.mean() / fraction, *bounds[1])
    residuals = increments - fraction * (level - x)
    unit_variance = exprel(-rate) * (np.exp(-rate) * x + 0.5 * fraction * level)
    vol = np.sqrt(np.mean(residuals**2 / unit_variance))
    guess = np.clip([rate, level, vol], bounds[:, 0], bounds[:, 1])

    if scheme == "exact_mle":
        from scipy.stats import ncx2

        def log_density(params):
            decay, scale, df = _cir_transition(*params)
            observation = following / scale
            nc = decay * x / scale
            logpdf = ncx2.logpdf(observation, df, nc)
            # At large degrees of freedom the scaled Bessel function in logpdf can
            # underflow even at the mode. SciPy's pdf evaluates the same law via Boost.
            missing = ~np.isfinite(logpdf)
            if missing.any():
                logpdf[missing] = np.log(ncx2.pdf(observation[missing], df, nc[missing]))
            return logpdf - np.log(scale)
    elif scheme == "kessler_mle":
        from pymle.core.TransitionDensity import KesslerDensity
        from pymle.models import CIR

        class DifferentiatedCIR(CIR):
            """Analytical spatial derivatives keep PyMLE's Kessler likelihood smooth."""

            def drift_x(self, x, t):
                return -self.params[0]

            def diffusion_x(self, x, t):
                return self.params[2] / (2.0 * np.sqrt(x))

            def diffusion_xx(self, x, t):
                return -self.params[2] / (4.0 * x * np.sqrt(x))

        model = DifferentiatedCIR()
        density = KesslerDensity(model)

        def log_density(params):
            model.params = params
            return np.log(density(x0=x, xt=following, t0=0.0, dt=1.0))
    elif scheme == "ozaki_mle":
        # Y = 2 sqrt(X) has constant diffusion vol. Include dY/dX in the raw-return density.
        transformed = 2.0 * np.sqrt(path)
        y = transformed[:-1]
        dy = np.diff(transformed)
        log_jacobian = -0.5 * np.log(following)

        def log_density(params):
            rate, level, vol = params
            inverse_term = 2.0 * rate * level - 0.5 * vol**2
            drift = inverse_term / y - 0.5 * rate * y
            slope = -inverse_term / y**2 - 0.5 * rate
            return _ozaki_logpdf(dy, y, drift, slope, vol, log_jacobian)
    else:
        raise ValueError(f"Unknown CIR fitting scheme {scheme!r}")

    return _maximize_likelihood(log_density, guess, bounds, len(x))


class CIRRewards:
    """Cox–Ingersoll–Ross returns sampled from the exact one-episode transition."""

    def __init__(self, xi, geometry, rng):
        self.xi, self.geometry, self.rng = xi, geometry, rng
        self.refresh(0.0, 0)

    def refresh(self, fitness, contributors):
        initial, *log_params = np.asarray([fitness, contributors, self.geometry, 1.0]) @ self.xi
        if not math.isfinite(initial) or initial < 0:
            raise ValueError("CIR Xi must predict a nonnegative initial episode return")
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            self.decay, self.scale, self.df = _cir_transition(*np.exp(log_params))
        if not np.isfinite([self.decay, self.scale, self.df]).all() or self.scale <= 0 or self.df <= 0:
            raise ValueError("Xi predicts unusable CIR parameters")
        self.value = float(initial)

    def sample(self, count):
        returns = []
        for _ in range(count):
            returns.append(self.value)
            noncentrality = self.decay * self.value / self.scale
            self.value = self.scale * self.rng.noncentral_chisquare(self.df, noncentrality)
        return returns


class PeralVerhulstRewards:
    """Positive stochastic logistic process, dX = k(mu-X)X dt + sigma X dW."""

    def __init__(self, xi, geometry, rng):
        self.xi, self.geometry, self.rng = xi, geometry, rng
        self.refresh(0.0, 0)

    def refresh(self, fitness, contributors):
        initial, log_k, log_mu, log_sigma = np.asarray([fitness, contributors, self.geometry, 1.0]) @ self.xi
        if not math.isfinite(initial) or initial <= 0:
            raise ValueError("Peral-Verhulst Xi must predict a strictly positive initial episode return")
        self.log_value = math.log(initial)
        # Split each episode into four steps. Each half drift-step is the exact logistic
        # flow, affine in 1/X. The stochastic step is exact geometric Brownian motion.
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            half_growth = np.exp(log_k + log_mu) / 8.0
            self.log_decay = -half_growth
            self.log_input = np.log(-np.expm1(-half_growth)) - log_mu
            self.noise = np.exp(log_sigma) / 2.0
            self.noise_drift = -0.5 * self.noise**2
        if not np.isfinite([self.log_value, self.log_decay, self.log_input, self.noise, self.noise_drift]).all():
            raise ValueError("Xi predicts unusable Peral-Verhulst parameters")

    def sample(self, count):
        # The split step is affine in 1/X. Update its logarithm without exponentiating
        # a large growth rate or subtracting cumulative sums from previous episodes.
        shocks = self.noise_drift + self.noise * self.rng.standard_normal((count, 4))
        log_a = 2 * self.log_decay - shocks
        log_b = self.log_input + np.logaddexp(0.0, self.log_decay - shocks)
        log_z = -self.log_value
        returns = []
        for slopes, inputs in zip(log_a, log_b, strict=True):
            returns.append(math.exp(-log_z))
            for slope, intercept in zip(slopes, inputs, strict=True):
                log_z = np.logaddexp(slope + log_z, intercept)
        self.log_value = -log_z
        if not math.isfinite(log_z) or not all(0 < value < math.inf for value in returns):
            raise ValueError("Peral-Verhulst episode return is outside the positive floating-point range")
        return returns


def reward_process_class(artifact):
    name = artifact.get("process_id", "ou") if isinstance(artifact, dict) else "ou"
    if name == "ou":
        return RewardProcess
    if name == "peral_verhulst":
        return PeralVerhulstRewards
    if name == "cir":
        return CIRRewards
    raise ValueError(f"Unsupported reward process {name!r}")
