"""Week 3 / 4: distribution-level evaluation of the diffusion sampler trained on M (train_m.py).

Same grids and metrics as neuralyarn/analysis/m_target/c_eval_baselines.py, so the rows can be put in the same table:
  target p*(wo|wi) = Y(NN-M) / ∫Y dω (lobe.target_pdf, NN-M = neuralyarn/checkpoints/<material>_fixed),
  wi on lobe.wi_grid(18, 16), wo on lobe.wo_grid(180, 360); KL(p*||q) and relative variance ∫p*^2/q dω - 1.
The sampler density q at a direction = sum over the two yarn-chart points of that direction of the inverse-ODE density,
divided by cos(theta) (solid angle), exactly what the fixed MyYarnBSDF.pdf() returns.  Reported with q renormalised on
the grid (as C) and also ∫q dω before renormalisation (should be ~1).

Extra checks:
  * unbiasedness for 6 incident directions: E[Y(NN-M(wo)) / q_fwd(wo)] over forward samples vs ∫ Y(NN-M) dω,
    with q_fwd = forward Jacobian density of the sampled chart point + inverse-ODE density of the other chart point
  * forward vs inverse PDF of the same samples (median, 5-95 % range)
  * heat maps at the slide-7 incident direction: NN-M target, diffusion sampler, paper lobe (fit_pdf parameters)

Usage (conda env bsdf35):  python eval_diffusion_m.py [--tag m_fleece_fixed] [--T 8 4] [--network rectify|simpler] [--material fleece]
Outputs results/eval_<tag>_<network>.json, results/eval_<tag>_<network>_per_wi.csv, figures/eval_<tag>_<network>.png
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LRC = os.path.dirname(HERE)
RENDERING = os.path.join(os.path.dirname(LRC), 'rendering')
NEURALYARN = '/home/suno/research/neuralyarn'
sys.path.insert(0, RENDERING)                       # BSDF repo utils first (network classes, ODE sampling)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import utils.mlp_brdf_sampling as mbs  # noqa: E402
from utils.model import NN_cond_pos, NN_cond_pretrain_spherical_one  # noqa: E402
sys.path.insert(0, os.path.join(NEURALYARN, 'analysis', 'm_lobe_gap'))
sys.path.insert(0, os.path.join(NEURALYARN, 'analysis', 'paper_sampler'))
import lobe  # noqa: E402
import paper_lobe as pl  # noqa: E402

dev = torch.device('cuda')
mbs._torch_device = dev
MATERIAL = sys.argv[sys.argv.index('--material') + 1] if '--material' in sys.argv else 'fleece'
MAT = f'{MATERIAL}_fixed'
lobe.RETRAINED_MODEL_M[MAT] = os.path.join(NEURALYARN, 'checkpoints', MAT, 'model_m.pth')
_base = lobe.base_material
lobe.base_material = lambda m: MATERIAL if m == MAT else _base(m)


def yarn_chart(v):
    """local vectors (x = tangent, z = normal) -> yarn chart (theta = asin x, phi = atan2(z, y))"""
    return torch.stack([torch.asin(v[..., 0].clamp(-1, 1)), torch.atan2(v[..., 2], v[..., 1])], -1)


def other_chart(tp):
    t = tp[:, 0]
    return torch.stack([torch.where(t >= 0, math.pi - t, -math.pi - t), tp[:, 1] + math.pi], 1)


def canonical(tp):
    th, ph = tp[:, 0], tp[:, 1]
    v = torch.stack([torch.sin(th), torch.cos(th) * torch.cos(ph), torch.cos(th) * torch.sin(ph)], 1)
    return yarn_chart(v)


class Sampler:
    def __init__(self, ckpt_dir, network, T):
        self.T = T
        self.D_sample = NN_cond_pos(input_dim=6, output_dim=2, N_NEURONS=32, POSITIONAL_ENCODING_BASIS_NUM=5).to(dev)
        name = 'brdf_rectify_network26.pth' if network == 'rectify' else 'brdf_diffusion_network_simpler26.pth'
        self.D_sample.load_state_dict(torch.load(os.path.join(ckpt_dir, name), map_location=dev))
        self.D_sample.eval()
        self.D_base = NN_cond_pretrain_spherical_one(input_dim=2, N_NEURONS=16).to(dev)
        self.D_base.load_state_dict(torch.load(os.path.join(ckpt_dir, 'brdf_pretrain_network26.pth'), map_location=dev))

    def pdf_tp(self, wo_tp, wi_tp):
        """density in the chart at canonical points, both chart points summed (MyYarnBSDF._pdf_theta_phi)"""
        out = []
        for a, b in zip(wo_tp.split(1 << 18), wi_tp.split(1 << 18)):
            p = mbs.network_pdf_spherical(self.D_base, self.D_sample, a, b, T=self.T)
            p = p + mbs.network_pdf_spherical(self.D_base, self.D_sample, other_chart(a), b, T=self.T)
            out.append(p.detach())
        return torch.cat(out)

    def sample(self, wi_tp):
        wo_raw, p_raw = mbs.network_sampling_spherical(self.D_base, self.D_sample, wi_tp, T=self.T)
        wo = canonical(wo_raw.detach())
        in_chart = wo_raw[:, 0].abs() <= math.pi / 2
        other = torch.where(in_chart[:, None], other_chart(wo), wo)
        p = p_raw.detach() + mbs.network_pdf_spherical(self.D_base, self.D_sample, other, wi_tp, T=self.T).detach()
        return wo, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='m_fleece_fixed')
    ap.add_argument('--material', default='fleece', help='NN-M target neuralyarn/checkpoints/<material>_fixed')
    ap.add_argument('--T', type=int, nargs='*', default=[8, 4])
    ap.add_argument('--network', default='rectify', choices=['rectify', 'simpler'])
    ap.add_argument('--n_unbiased', type=int, default=1 << 18)
    ap.add_argument('--mix', type=float, nargs='*', default=[0.05, 0.1, 0.2],
                    help='defensive mixtures (1-eps) q + eps q_fallback, fallback = uniform sphere or paper lobe')
    ap.add_argument('--skip_unbiased', action='store_true')
    a = ap.parse_args()
    ckpt = os.path.join(LRC, 'checkpoints_new', f'bsdf_26_{a.tag}')
    t0 = time.time()
    grid, wig = lobe.wo_grid(180, 360), lobe.wi_grid(18, 16)
    model = lobe.load_model_m(MAT, torch.float64)
    wo_tp = yarn_chart(grid['wo']).float().to(dev)
    cos_o = torch.cos(wo_tp[:, 0]).clamp(min=1e-6).double()
    dA = grid['dA'].to(dev)
    th, ph = wig['theta'].numpy(), wig['phi'].numpy()
    k_slide = int(np.argmin((th - math.radians(65)) ** 2 + (ph - math.radians(-85)) ** 2))
    res = {'tag': a.tag, 'network': a.network, 'rows': {}, 'unbiased': {}, 'fwd_vs_inv': {}}
    per_wi = {}
    heat = {}
    dpdf = np.load(os.path.join(NEURALYARN, 'checkpoints', MAT, 'pdf.npz'))
    lobe_par = (float(dpdf['beta_M']), float(dpdf['gamma_M']), float(dpdf['kappa_M']))
    angle = lobe.twist_angle(MAT)
    for T in a.T:
        S = Sampler(ckpt, a.network, T)
        kl, rv, zq = [], [], []
        mix = {(fb, e): ([], []) for fb in ('uniform', 'lobe') for e in a.mix}
        for k in range(wig['wi'].shape[0]):
            wi = wig['wi'][k]
            p, _ = lobe.target_pdf(model, wi, grid)
            p = p.to(dev)
            wi_tp = yarn_chart(wi[None, :]).float().to(dev).expand(wo_tp.shape[0], 2)
            q = S.pdf_tp(wo_tp, wi_tp).double() / cos_o
            z = (q * dA).sum()
            qn = q / z
            m = lobe.gap_metrics(p, qn.clamp(min=1e-300), dA)
            kl.append(float(m['kl'])); rv.append(float(m['relvar'])); zq.append(float(z))
            if a.mix:
                ql = pl.pdf_M(wi[None, :].expand_as(grid['wo']), grid['wo'], angle, *lobe_par).to(dev)
                fbs = {'uniform': torch.full_like(qn, 1.0 / (4 * math.pi)), 'lobe': ql / (ql * dA).sum()}
                for (fb, e), (lk, lr) in mix.items():
                    mm = lobe.gap_metrics(p, (1 - e) * qn + e * fbs[fb], dA)
                    lk.append(float(mm['kl'])); lr.append(float(mm['relvar']))
            if k == k_slide:
                heat[f'T{T}'] = qn.cpu().numpy().reshape(grid['shape'])
                heat['target'] = p.cpu().numpy().reshape(grid['shape'])
        for (fb, e), (lk, lr) in mix.items():
            lk, lr = np.array(lk), np.array(lr)
            res['rows'][f'diffusion ({a.network}, T={T}) + {e:g} {fb}'] = {
                'kl': {'mean': float(lk.mean()), 'median': float(np.median(lk))},
                'relvar': {'mean': float(lr.mean()), 'median': float(np.median(lr)), 'max': float(lr.max())},
                'slide_wi': {'kl': float(lk[k_slide]), 'relvar': float(lr[k_slide])}}
            print(f'   mix T={T} {e:g} {fb:7s}: KL mean {lk.mean():.3f}  relvar mean {lr.mean():.3f} '
                  f'med {np.median(lr):.3f} max {lr.max():.2f}  slide rv {lr[k_slide]:.2f}', flush=True)
        kl, rv, zq = map(np.array, (kl, rv, zq))
        name = f'diffusion ({a.network}, T={T})'
        res['rows'][name] = {'kl': {'mean': float(kl.mean()), 'median': float(np.median(kl))},
                             'relvar': {'mean': float(rv.mean()), 'median': float(np.median(rv))},
                             'int_q': {'mean': float(zq.mean()), 'min': float(zq.min()), 'max': float(zq.max())},
                             'slide_wi': {'kl': float(kl[k_slide]), 'relvar': float(rv[k_slide])}}
        per_wi[f'T{T}'] = (kl, rv, zq)
        print(f'{name}: KL mean {kl.mean():.3f} med {np.median(kl):.3f}  relvar mean {rv.mean():.3f} '
              f'med {np.median(rv):.3f}  ∫q {zq.mean():.4f} [{zq.min():.4f}, {zq.max():.4f}]  '
              f'slide KL {kl[k_slide]:.2f} rv {rv[k_slide]:.2f}  ({time.time() - t0:.0f}s)', flush=True)

        # unbiasedness and forward/inverse consistency at 6 incident directions
        tests = []
        for tdeg, pdeg in (() if a.skip_unbiased else ((10, 30), (45, 90), (65, -85), (80, 0), (30, -150), (60, 160))):
            wi = lobe.sph_to_local(torch.tensor(math.radians(tdeg), dtype=torch.float64),
                                   torch.tensor(math.radians(pdeg), dtype=torch.float64))
            wi_tp = yarn_chart(wi[None, :]).float().to(dev).expand(a.n_unbiased, 2).contiguous()
            wo, pf = S.sample(wi_tp)
            cos_w = torch.cos(wo[:, 0]).clamp(min=1e-6)
            q_sa = pf / cos_w
            wo_vec = torch.stack([torch.sin(wo[:, 0]), torch.cos(wo[:, 0]) * torch.cos(wo[:, 1]),
                                  torch.cos(wo[:, 0]) * torch.sin(wo[:, 1])], 1).double().cpu()
            y = lobe.luminance(lobe.nnm_rgb(model, wi, wo_vec)).to(dev)
            ok = torch.isfinite(q_sa) & (q_sa > 0)
            w = torch.where(ok, y / q_sa.double(), torch.zeros_like(y))
            alb = float((lobe.luminance(lobe.nnm_rgb(model, wi, grid['wo'])) * grid['dA']).sum())
            ratio = float(w.mean()) / alb
            se = float(w.std()) / math.sqrt(len(w)) / alb
            pinv = S.pdf_tp(wo, wi_tp)
            rr = (pinv[ok] / pf[ok]).cpu().numpy()
            tests.append({'theta_i': tdeg, 'phi_i': pdeg, 'E_weight/albedo': ratio, 'se': se,
                          'inv/fwd_median': float(np.median(rr)), 'inv/fwd_p05': float(np.quantile(rr, 0.05)),
                          'inv/fwd_p95': float(np.quantile(rr, 0.95))})
            print(f'   unbiased T={T} wi ({tdeg}, {pdeg}): E[w]/albedo {ratio:.4f} ± {se:.4f}  '
                  f'inv/fwd med {np.median(rr):.3f} [{np.quantile(rr, 0.05):.3f}, {np.quantile(rr, 0.95):.3f}]', flush=True)
        res['unbiased'][f'T{T}'] = tests

    # paper lobe with fit_pdf parameters at the slide wi, for the figure
    wi = wig['wi'][k_slide]
    q = pl.pdf_M(wi[None, :].expand_as(grid['wo']), grid['wo'], angle, *lobe_par)
    heat['lobe'] = (q / (q * grid['dA']).sum()).numpy().reshape(grid['shape'])

    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    stem = f'eval_{a.tag}_{a.network}'
    with open(os.path.join(HERE, 'results', stem + '.json'), 'w') as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(HERE, 'results', stem + '_per_wi.csv'), 'w') as f:
        f.write('theta_i_deg,phi_i_deg,' + ','.join(f'{t}_{c}' for t in per_wi for c in ('kl', 'relvar', 'int_q')) + '\n')
        for i in range(len(th)):
            f.write(f'{np.degrees(th[i]):.2f},{np.degrees(ph[i]):.2f},' +
                    ','.join(f'{v[i]:.6g}' for t in per_wi for v in per_wi[t]) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    panels = [('NN-M target', heat['target'])] + [(f'diffusion T={T}', heat[f'T{T}']) for T in a.T] + \
             [('paper lobe (fit_pdf params)', heat['lobe'])]
    vmax = heat['target'].max()
    norm = mcolors.LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    fig, axs = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4))
    for ax, (n, img) in zip(axs, panels):
        ax.imshow(np.clip(img, norm.vmin, None), origin='lower', extent=[-180, 180, 0, 180], aspect='auto',
                  cmap='inferno', norm=norm)
        ax.set_title(n, fontsize=10)
        ax.set_xlabel('phi_o [deg] (from tangent x)'); ax.set_ylabel('theta_o [deg] (from normal z)')
    fig.suptitle(f'wi: theta {np.degrees(th[k_slide]):.1f}, phi {np.degrees(ph[k_slide]):.1f} deg (normal-based); '
                 'density per sr, log scale')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'figures', stem + '.png'), dpi=110)
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
