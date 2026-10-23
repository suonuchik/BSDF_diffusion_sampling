"""MCMC training samples (theta_i, phi_i, theta_o, phi_o) for the M target (nnm_target), in the yarn chart.

Same scheme as utils/emcee_sampling.emcee_mcmc_yarn (theta_i split into `piecewise` slices, one emcee run per
slice, 49 walkers, burn-in then nsteps), with two differences:
  * wi is restricted to the hemisphere NN-M was trained on: wi.z = cos(theta_i) sin(phi_i) > 0, i.e. phi_i in (0, pi)
  * the log-probability is evaluated for all walkers at once (emcee vectorize=True) instead of one sample per call
    in a process pool, since NN-M is evaluated in batches.
The joint density is the target's chart density p(wi, wo) ∝ eval(wi, wo), as in emcee_mcmc_yarn, so samples are
correct conditionally on wi.
"""
import math

import emcee
import numpy as np
import torch


def make_lnprob(target, theta_min, theta_max, fixed_wi=None):
    def lnprob(p):
        p = np.atleast_2d(p)
        if fixed_wi is not None:                               # 2-D chain over wo only (for tests)
            p = np.concatenate([np.broadcast_to(fixed_wi, (p.shape[0], 2)), p], 1)
        ti, pi, to, po = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        ok = (ti > theta_min) & (ti < theta_max) & (pi > 0) & (pi < math.pi) \
            & (to > -math.pi / 2) & (to < math.pi / 2) & (po > -math.pi) & (po < math.pi)
        out = np.full(p.shape[0], -np.inf)
        if ok.any():
            v = target.eval(torch.from_numpy(p[ok, 0:2]), torch.from_numpy(p[ok, 2:4])).double().cpu().numpy()
            out[ok] = np.where(v > 0, np.log(np.maximum(v, 1e-300)), -np.inf)
        return out
    return lnprob


def run_mcmc_m(target, nsteps=40000, nwalkers=49, piecewise=10, burn_in=10000, seed=0, progress=True):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    all_samples = []
    for i in range(piecewise):
        th_min = i / piecewise * math.pi - math.pi / 2
        th_max = (i + 1) / piecewise * math.pi - math.pi / 2
        ti = rng.uniform(th_min, th_max, nwalkers)
        pi = rng.uniform(0.0, math.pi, nwalkers)
        to = rng.uniform(-math.pi / 2, math.pi / 2, nwalkers)
        po = rng.uniform(-math.pi, math.pi, nwalkers)
        p0 = np.stack([ti, pi, to, po], 1)
        sampler = emcee.EnsembleSampler(nwalkers, 4, make_lnprob(target, th_min, th_max), vectorize=True)
        state = sampler.run_mcmc(p0, burn_in, progress=progress)
        sampler.reset()
        sampler.run_mcmc(state, nsteps, progress=progress)
        all_samples.append(sampler.get_chain(flat=True))
        print(f'slice {i + 1}/{piecewise}: theta_i in ({math.degrees(th_min):.0f}, {math.degrees(th_max):.0f}) deg, '
              f'acceptance {np.mean(sampler.acceptance_fraction):.3f}', flush=True)
    return np.concatenate(all_samples)


def run_mcmc_fixed_wi(target, wi_tp, nsteps=20000, nwalkers=49, burn_in=5000, seed=0, progress=False):
    """2-D chain over wo for one fixed wi (test helper)."""
    rng = np.random.default_rng(seed)
    p0 = np.stack([rng.uniform(-math.pi / 2, math.pi / 2, nwalkers), rng.uniform(-math.pi, math.pi, nwalkers)], 1)
    lnp = make_lnprob(target, -math.pi / 2, math.pi / 2, fixed_wi=np.asarray(wi_tp, dtype=np.float64))
    sampler = emcee.EnsembleSampler(nwalkers, 2, lnp, vectorize=True)
    state = sampler.run_mcmc(p0, burn_in, progress=progress)
    sampler.reset()
    sampler.run_mcmc(state, nsteps, progress=progress)
    return sampler.get_chain(flat=True), float(np.mean(sampler.acceptance_fraction))
