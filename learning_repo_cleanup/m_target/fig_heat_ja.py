"""Japanese presentation figure: M PDF at the RDM-grid incident direction next to the slide-7 one
(normal-based theta_i 63.4, phi_i -86 deg; same wi as neuralyarn/analysis/m_target/b_heatmap_ja.py).

Panels: target p* (retrained NN-M, <material>_fixed) | diffusion sampler T=8 | T=4 | paper lobe eq. (10) with the
<material>_fixed pdf.npz parameters.  --mix: target | diffusion T=4 alone | 0.9 diffusion T=4 + 0.1 lobe (no lobe panel).
KL(p*||q) and relative variance on lobe.wo_grid(180, 360), as eval_diffusion_m.py.
--wi THETA PHI (normal-based, deg) replaces the default incident direction; the title then shows one decimal.
Usage (conda env bsdf35):  python fig_heat_ja.py [--tag m_fleece_fixed] [--material fleece] [--mix] [--wi 82.5 123.75]
Output: figures/heat_<tag>[_mix][_t<theta>_p<phi>]_ja.{png,pdf}
"""
import argparse
import math
import os

import numpy as np
import torch

import eval_diffusion_m as E

lobe, pl = E.lobe, E.pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='m_fleece_fixed')
    ap.add_argument('--material', default='fleece')
    ap.add_argument('--mix', action='store_true')
    ap.add_argument('--wi', type=float, nargs=2)
    a = ap.parse_args()
    grid = lobe.wo_grid(180, 360)
    dA = grid['dA']
    t_i, p_i = a.wi or (63.40909, -85.99999)  # default: RDM grid bin centre nearest (65, -85)
    wi = lobe.sph_to_local(torch.tensor(math.radians(t_i), dtype=torch.float64),
                           torch.tensor(math.radians(p_i), dtype=torch.float64))
    p, _ = lobe.target_pdf(lobe.load_model_m(E.MAT, torch.float64), wi, grid)

    wo_tp = E.yarn_chart(grid['wo']).float().to(E.dev)
    cos_o = torch.cos(wo_tp[:, 0]).clamp(min=1e-6).double()
    wi_tp = E.yarn_chart(wi[None, :]).float().to(E.dev).expand(wo_tp.shape[0], 2)
    ckpt = os.path.join(E.LRC, 'checkpoints_new', f'bsdf_26_{a.tag}')
    diff = {}
    for T in ((4,) if a.mix else (8, 4)):
        q = (E.Sampler(ckpt, 'rectify', T).pdf_tp(wo_tp, wi_tp).double() / cos_o).cpu()
        diff[T] = q / (q * dA).sum()
    d = np.load(os.path.join(E.NEURALYARN, 'checkpoints', E.MAT, 'pdf.npz'))
    q = pl.pdf_M(wi[None, :].expand_as(grid['wo']), grid['wo'], lobe.twist_angle(E.MAT),
                 float(d['beta_M']), float(d['gamma_M']), float(d['kappa_M']))
    q_lobe = q / (q * dA).sum()
    if a.mix:
        qs = [('拡散モデルのみ(T = 4)', diff[4]), ('拡散モデル + 先行研究 10%(T = 4)', 0.9 * diff[4] + 0.1 * q_lobe)]
    else:
        qs = [(f'拡散モデル(T = {T})', q) for T, q in diff.items()] + [('先行研究の PDF', q_lobe)]

    panels = [('目標(学習し直した NN-M)', p)]
    for name, q in qs:
        m = lobe.gap_metrics(p, q.clamp(min=1e-300), dA)
        panels.append((f'{name}\nKL {float(m["kl"]):.3f}、相対分散 {float(m["relvar"]):.3f}', q))
        print(f'{name}: KL {float(m["kl"]):.3f}  relvar {float(m["relvar"]):.3f}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.colors as mcolors
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    for f in ('YuGothR.ttc', 'YuGothM.ttc', 'YuGothB.ttc'):
        if os.path.exists(os.path.join('/mnt/c/Windows/Fonts', f)):
            fm.fontManager.addfont(os.path.join('/mnt/c/Windows/Fonts', f))
    # DejaVu first so Greek letters and ° keep half-width glyphs; Japanese falls back to Yu Gothic
    plt.rcParams.update({'font.family': ['DejaVu Sans', 'Yu Gothic'], 'font.size': 13})

    vmax = float(p.max())
    norm = mcolors.LogNorm(vmin=vmax * 1e-3, vmax=vmax)
    n = len(panels)
    fig = plt.figure(figsize=(5 * n, 5.6))
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.05], wspace=0.25, left=0.18 / n, right=1 - 0.22 / n,
                          top=0.8, bottom=0.12)
    for c, (name, img) in enumerate(panels):
        ax = fig.add_subplot(gs[0, c])
        im = ax.imshow(np.clip(img.numpy().reshape(grid['shape']), norm.vmin, None), origin='lower',
                       extent=[-180, 180, 0, 180], aspect='auto', cmap='inferno', norm=norm)
        ax.set_title(name, fontsize=15)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xlabel('φo')
        if c == 0:
            ax.set_ylabel('θo')
        else:
            ax.set_yticklabels([])
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, n]))
    cb.set_label('密度 [1/sr](対数)')
    fmt = '.1f' if a.wi else '.0f'
    fig.suptitle(f'入射方向 θi = {t_i:{fmt}}°, φi = {p_i:{fmt}}° での M の PDF', fontsize=16)
    os.makedirs(os.path.join(E.HERE, 'figures'), exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(E.HERE, 'figures', f'heat_{a.tag}{"_mix" if a.mix else ""}{f"_t{t_i:g}_p{p_i:g}" if a.wi else ""}_ja.{ext}'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
