"""Week 2 / E: does the MCMC on the NN-M target produce the right distribution?

1. For fixed incident directions (incl. the slide-7 one), run a 2-D chain over wo and compare its histogram with
   the target's chart density integrated over the same bins: total-variation distance TV(chain, exact).
   Noise floor: TV between two chains with different seeds.
2. A short full 4-D run (all theta_i slices) to check the wi range (phi_i in (0, pi)), acceptance and the time,
   extrapolated to the production settings (10 slices x 49 walkers x (10000 + 40000) steps).
Run (conda env bsdf35):  python e_test_mcmc.py [model_m.pth]
Outputs results/e_test_mcmc.txt, figures/e_test_mcmc.png
"""
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nnm_target import nnm_target, chart_density_grid  # noqa: E402
from mcmc_m import run_mcmc_fixed_wi, run_mcmc_m  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else '/home/suno/research/neuralyarn/checkpoints/fleece/model_m.pth'
NT, NP = 45, 90                     # histogram bins (4 deg), as the RDM
torch.set_num_threads(8)


def yarn_angles_from_normal_based(theta_deg, phi_deg):
    """incident direction given as (theta from z, phi from x) -> yarn chart (theta = asin x, phi = atan2(z, y))"""
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    v = (math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t))
    return math.asin(v[0]), math.atan2(v[2], v[1])


def exact_bins(target, wi):
    d, cell = chart_density_grid(target, wi, NT * 4, NP * 4)
    return (d * cell).reshape(NT, 4, NP, 4).sum((1, 3)).numpy()


def hist(samples):
    h, _, _ = np.histogram2d(samples[:, 0], samples[:, 1], bins=[NT, NP],
                             range=[[-math.pi / 2, math.pi / 2], [-math.pi, math.pi]])
    return h / h.sum()


def main():
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    report = open(os.path.join(HERE, 'results', 'e_test_mcmc.txt'), 'w')

    def log(s):
        print(s, flush=True)
        report.write(s + '\n')

    target = nnm_target(MODEL)
    log(f'NN-M: {MODEL}')
    cases = {'slide 7 (normal-based theta 65, phi -85)': yarn_angles_from_normal_based(65, -85),
             'yarn theta 0, phi 90 (normal incidence)': (0.0, math.pi / 2),
             'yarn theta -50, phi 30': (math.radians(-50), math.radians(30))}
    figs = []
    for name, wi in cases.items():
        t0 = time.time()
        s1, acc1 = run_mcmc_fixed_wi(target, wi, seed=1)
        s2, _ = run_mcmc_fixed_wi(target, wi, seed=2)
        ex = exact_bins(target, wi)
        h1, h2 = hist(s1), hist(s2)
        tv, tv_noise = 0.5 * np.abs(h1 - ex).sum(), 0.5 * np.abs(h1 - h2).sum()
        log(f'[1] {name}: wi(yarn) = ({math.degrees(wi[0]):.1f}, {math.degrees(wi[1]):.1f}) deg, '
            f'{len(s1):,} samples, acceptance {acc1:.2f}: TV(chain, exact) {tv:.3f}, '
            f'TV(chain, chain) {tv_noise:.3f}  ({time.time() - t0:.0f}s)')
        figs.append((name, ex, h1))

    t0 = time.time()
    n_steps, burn = 2000, 500
    s = run_mcmc_m(target, nsteps=n_steps, burn_in=burn, progress=False)
    dt = time.time() - t0
    full = dt * (10000 + 40000) / (n_steps + burn)
    log(f'[2] short 4-D run: {len(s):,} samples in {dt:.0f}s; phi_i range ({math.degrees(s[:, 1].min()):.1f}, '
        f'{math.degrees(s[:, 1].max()):.1f}) deg, theta_i range ({math.degrees(s[:, 0].min()):.1f}, '
        f'{math.degrees(s[:, 0].max()):.1f}) deg; production run (10000 + 40000 steps) ~ {full / 60:.0f} min')
    report.close()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(figs), 2, figsize=(9, 3.2 * len(figs)))
    for r, (name, ex, h) in enumerate(figs):
        vmax = ex.max()
        for c, (img, lab) in enumerate(((ex, 'NN-M target (exact)'), (h, 'MCMC histogram'))):
            ax = axs[r, c]
            ax.imshow(img, origin='lower', extent=[-180, 180, -90, 90], aspect='auto', cmap='inferno', vmin=0, vmax=vmax)
            ax.set_title(f'{lab}\n{name}', fontsize=8)
            ax.set_xlabel('phi_o [deg]'); ax.set_ylabel('theta_o [deg]')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'figures', 'e_test_mcmc.png'), dpi=120)


if __name__ == '__main__':
    main()
