"""Week 2 / D: time per sample of the sampler components, all in PyTorch on the same device (fair comparison).

Components (batch of N directions, after warm-up, CUDA-synchronised):
  diffusion  : forward ODE sampling with Jacobian PDF (T = 8 and 4), inverse-ODE PDF (T = 8 and 4)
               (Khungurn checkpoint bsdf_26_yarn_curve; the cost does not depend on the target)
  NN-M       : Model_M evaluation (the eval of the M part, needed by every sampler)
  lobe       : Soh-style analytic M lobe in PyTorch: Gaussian(theta) x Gaussian(phi) + uniform sphere, sample + PDF
The render-level ratio comes from the stage-4/5 renders of bias_check (128 spp, same scene):
analytic Khungurn sampler 738 s, NN sampler 958 s (original plugin) / 1607 s (fixed plugin, 3 inverse ODEs per sample).
Run (conda env bsdf35):  python d_benchmark.py [N]
Outputs results/d_benchmark.txt
"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
RENDERING = os.path.join(REPO, 'rendering')
sys.path.insert(0, RENDERING)
from utils.model import NN_cond_pos, NN_cond_pretrain_spherical_one  # noqa: E402
import utils.mlp_brdf_sampling as mbs  # noqa: E402
sys.path.insert(0, HERE)
from nnm_target import Model_M  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 18
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mbs._torch_device = dev
CKPT = os.path.join(REPO, 'learning_repo_cleanup', 'checkpoints_new', 'bsdf_26_yarn_curve')
NNM = '/home/suno/research/neuralyarn/checkpoints/fleece/model_m.pth'


def timed(fn, reps=10):
    fn()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main():
    D_sample = NN_cond_pos(input_dim=6, output_dim=2, N_NEURONS=32, POSITIONAL_ENCODING_BASIS_NUM=5).to(dev)
    D_sample.load_state_dict(torch.load(os.path.join(CKPT, 'brdf_rectify_network26.pth'), map_location=dev))
    D_sample.eval()
    D_base = NN_cond_pretrain_spherical_one(input_dim=2, N_NEURONS=16).to(dev)
    D_base.load_state_dict(torch.load(os.path.join(CKPT, 'brdf_pretrain_network26.pth'), map_location=dev))
    nnm = Model_M()
    nnm.load_state_dict(torch.load(NNM, map_location='cpu', weights_only=True))
    nnm = nnm.eval().to(dev)

    g = torch.Generator(device=dev).manual_seed(0)
    wi = torch.stack([torch.rand(N, device=dev, generator=g) * math.pi - math.pi / 2,
                      torch.rand(N, device=dev, generator=g) * math.pi], 1)
    wo = torch.stack([torch.rand(N, device=dev, generator=g) * math.pi - math.pi / 2,
                      torch.rand(N, device=dev, generator=g) * 2 * math.pi - math.pi], 1)
    x6 = torch.randn(N, 6, device=dev)

    # analytic lobe (Soh-style): uct-Gaussian theta, uct-Gaussian phi, mixed with uniform sphere
    beta, gamma, kappa = 0.537, 1.0, 0.925

    def lobe_sample():
        u = torch.rand(N, 5, device=dev)
        th = -wi[:, 0] + beta * math.sqrt(2) * torch.erfinv(2 * u[:, 0] - 1).clamp(-5, 5)
        ph = wi[:, 1] + gamma * math.sqrt(2) * torch.erfinv(2 * u[:, 1] - 1).clamp(-5, 5)
        uni = u[:, 2] > kappa
        th = torch.where(uni, torch.asin(2 * u[:, 3] - 1), th.clamp(-math.pi / 2, math.pi / 2))
        ph = torch.where(uni, u[:, 4] * 2 * math.pi - math.pi, ph)
        return torch.stack([th, ph], 1)

    def lobe_pdf():
        g_t = torch.exp(-0.5 * ((wo[:, 0] + wi[:, 0]) / beta) ** 2) / (beta * math.sqrt(2 * math.pi))
        g_p = torch.exp(-0.5 * ((wo[:, 1] - wi[:, 1]) / gamma) ** 2) / (gamma * math.sqrt(2 * math.pi))
        return kappa * g_t * g_p / torch.cos(wo[:, 0]).clamp(min=1e-6) + (1 - kappa) / (4 * math.pi)

    @torch.no_grad()
    def nnm_eval():
        return nnm(x6)

    rows = []
    for T in (8, 4):
        rows.append((f'diffusion sample + forward PDF (T={T})',
                     timed(lambda: mbs.network_sampling_spherical(D_base, D_sample, wi, T=T))))
        rows.append((f'diffusion inverse-ODE PDF (T={T})',
                     timed(lambda: mbs.network_pdf_spherical(D_base, D_sample, wo, wi, T=T))))
    rows.append(('NN-M eval', timed(nnm_eval)))
    rows.append(('analytic lobe sample', timed(lobe_sample)))
    rows.append(('analytic lobe PDF', timed(lobe_pdf)))

    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    with open(os.path.join(HERE, 'results', 'd_benchmark.txt'), 'w') as f:
        head = f'device {dev} ({torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}), N = {N}'
        print(head); f.write(head + '\n')
        for name, t in rows:
            line = f'{name:42s} {t * 1e3:9.2f} ms per batch   {t / N * 1e9:8.1f} ns per sample'
            print(line); f.write(line + '\n')
        d8 = dict(rows)
        per = {
            'fixed plugin, T=8 (sample + 3 inverse PDFs)': d8['diffusion sample + forward PDF (T=8)'] + 3 * d8['diffusion inverse-ODE PDF (T=8)'],
            'fixed plugin, T=4 (sample + 3 inverse PDFs)': d8['diffusion sample + forward PDF (T=4)'] + 3 * d8['diffusion inverse-ODE PDF (T=4)'],
            'analytic lobe (sample + PDF)': d8['analytic lobe sample'] + d8['analytic lobe PDF'],
        }
        for name, t in per.items():
            line = f'per BSDF sample, {name:44s} {t / N * 1e9:8.1f} ns'
            print(line); f.write(line + '\n')


if __name__ == '__main__':
    main()
