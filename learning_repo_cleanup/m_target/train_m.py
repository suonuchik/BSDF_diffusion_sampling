"""Week 3: train the diffusion sampler on the multiple-scattering component M (retrained NN-M, fleece).

Pipeline (same as for the Khungurn fiber BSDF, bsdf_correct_sampling.py):
  1. MCMC training pairs (theta_i, phi_i, theta_o, phi_o) ∝ chart density of NN-M      (mcmc_m.run_mcmc_m)
  2. pretrain: base distribution (Gaussian theta x von Mises phi) per wi                 (bsdf_correct_sampling.pretrain_stage)
  3. diffusion: "simpler" (student) and "complex" (teacher) networks                    (bsdf_correct_sampling.diffusion_stage)
  4. rectify (Reflow): straighten the student with teacher samples                       (rectify_m below)
Stage 4 is a copy of bsdf_correct_sampling.rectify_stage with ONE change: the incident directions are drawn with
phi_i in (0, pi), i.e. wi.z > 0, the hemisphere NN-M was trained on (the original draws phi_i in (-pi, pi)).
Existing files are not modified.  Each stage is skipped when its checkpoint exists (as in the original script).

Checkpoints: checkpoints_new/bsdf_26_<tag>/brdf_{samples_emcee,pretrain_network,diffusion_network_simpler,
diffusion_network_complex,rectify_network}26.{npy,pth}  (idx 26 = fleece, so MyYarnBSDF can load it with ckpt_tag=<tag>)

Usage (conda env bsdf35, from anywhere):
    python train_m.py [--tag m_fleece_fixed] [--scale 1.0] [--model_m PATH]
    --scale 0.1 : pilot run (epochs and MCMC steps x 0.1), use another --tag
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LRC = os.path.dirname(HERE)                         # learning_repo_cleanup
os.chdir(LRC)                                       # bsdf_correct_sampling / utils use paths relative to it
sys.path.insert(0, LRC)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

import bsdf_correct_sampling as bcs  # noqa: E402  (pretrain_stage, diffusion_stage, helpers via its star imports)
from nnm_target import nnm_target  # noqa: E402
from mcmc_m import run_mcmc_m  # noqa: E402

IDX = 26
NNM_DEFAULT = '/home/suno/research/neuralyarn/checkpoints/fleece_fixed/model_m.pth'


def rectify_m(args, save_dir):
    """bsdf_correct_sampling.rectify_stage(is_yarn=True) with wi restricted to phi_i in (0, pi) (wi.z > 0)."""
    try:
        import tinycudann
        has_tcnn = True
    except ImportError:
        has_tcnn = False
        print('tinycudann not found - falling back to the PyTorch teacher network')
    print('Start training: rectify (M, phi_i in (0, pi))')
    pretrain_network = bcs.NN_cond_pretrain_spherical_one(input_dim=2, N_NEURONS=16, POSITIONAL_ENCODING_BASIS_NUM=3).to('cuda')
    pretrain_network.load_state_dict(torch.load(os.path.join(save_dir, f'brdf_pretrain_network{args.idx}.pth')))
    diffusion_network = bcs.NN_cond_pos(input_dim=6, output_dim=2, N_NEURONS=32, POSITIONAL_ENCODING_BASIS_NUM=5).to('cuda')
    diffusion_network.load_state_dict(torch.load(os.path.join(save_dir, f'brdf_diffusion_network_simpler{args.idx}.pth')))
    teacher_w = torch.load(os.path.join(save_dir, f'brdf_diffusion_network_complex{args.idx}.pth'))
    if has_tcnn:
        teacher = tinycudann.Network(n_input_dims=26, n_output_dims=2, network_config={
            'otype': 'FullyFusedMLP', 'activation': 'SiLU', 'output_activation': 'None', 'n_neurons': 64, 'n_hidden_layers': 6})
        bcs.load_pytorch_model_to_tinycuda(teacher, teacher_w, 26, 2)
    else:
        teacher = bcs.NN_cond_pos_spherical_complicate(input_dim=6, output_dim=2, N_NEURONS=64,
                                                       POSITIONAL_ENCODING_BASIS_NUM=5).to('cuda')
        teacher.load_state_dict(teacher_w)
    teacher.eval()
    T = args.timestep_rectify

    def dosampling(batchsize, omega_i):
        y = omega_i.repeat_interleave(batchsize, 0)
        with torch.no_grad():
            x = pretrain_network.sample(y, batchsize * len(omega_i))
        x0 = x.clone()
        y_enc = bcs.positional_encoding_1(y, 5)
        ones = torch.ones(batchsize * len(omega_i), 1, device='cuda')
        with torch.no_grad():
            for t in range(T):
                alpha = t / T * ones
                x2d = torch.cat([x[:, 0:1], torch.sin(x[:, 1:2]), torch.cos(x[:, 1:2])], 1)
                d = teacher(torch.cat([x2d, alpha, y_enc], 1)) if has_tcnn else teacher(x2d, alpha, y)
                x = x + d.float() / T
        return x, x0, y

    opt = torch.optim.Adam(diffusion_network.parameters(), lr=0.001)
    twopi = 2 * np.pi
    pbar = tqdm(total=args.num_epochs_rectify)
    for it in range(1, args.num_epochs_rectify):
        wi = bcs.stratified_sampling_2d(args.batchsize_rectify).cuda()
        wi[:, 0] = wi[:, 0] * np.pi - np.pi / 2          # theta_i in [-pi/2, pi/2] (yarn chart)
        wi[:, 1] = wi[:, 1] * np.pi                      # phi_i in (0, pi): wi.z > 0   <-- the only change
        x1, x0, y = dosampling(args.num_samples_rectify, wi)
        perm = torch.randperm(len(x1))
        x0, x1, y = x0[perm], x1[perm], y[perm]
        alpha = torch.linspace(0, 1, len(x1), device='cuda').reshape(-1, 1)
        dphi = x1[:, 1] - x0[:, 1]
        x1[:, 1] = torch.where(dphi < -np.pi, x1[:, 1] + twopi, torch.where(dphi > np.pi, x1[:, 1] - twopi, x1[:, 1]))
        xa = (1 - alpha) * x0 + alpha * x1
        xa2d = torch.cat([xa[:, 0:1], torch.sin(xa[:, 1:2]), torch.cos(xa[:, 1:2])], 1)
        pred = diffusion_network(xa2d, alpha, y)
        dphi = torch.where(dphi < -np.pi, dphi + twopi, torch.where(dphi > np.pi, dphi - twopi, dphi))
        target = torch.stack([x1[:, 0] - x0[:, 0], dphi], 1)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        opt.step()
        if it % args.show_iter == 0:
            pbar.set_description(f'Loss {loss.item():.10f}')
            pbar.update(args.show_iter)
        if it % args.save_iter == 0:
            bcs.save_model(diffusion_network, save_dir, f'brdf_rectify_network{args.idx}')
        opt.zero_grad()
    pbar.close()
    bcs.save_model(diffusion_network, save_dir, f'brdf_rectify_network{args.idx}')
    print('Finish training: rectify')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='m_fleece_fixed')
    ap.add_argument('--model_m', default=NNM_DEFAULT)
    ap.add_argument('--scale', type=float, default=1.0, help='fraction of epochs / MCMC steps (pilot: 0.1)')
    ap.add_argument('--save_root', default=os.path.join(LRC, 'checkpoints_new'))
    a = ap.parse_args()
    s = a.scale
    args = argparse.Namespace(                               # defaults of bsdf_correct_sampling.py
        idx=IDX, num_epochs_pretrain=max(10, int(10000 * s)), batchsize_pretrain=4900000 * 2,
        num_epochs_diffusion=max(10, int(40000 * s)), batchsize_diffusion=4900000, batchsize_diffusion_complex=500000,
        num_epochs_rectify=max(10, int(40000 * s)), timestep_rectify=8, num_samples_rectify=2 ** 10, batchsize_rectify=2 ** 4,
        save_iter=100, show_iter=10)
    save_dir = os.path.join(a.save_root, f'bsdf_{IDX}_{a.tag}')
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'README.txt'), 'w') as f:
        f.write(f'Diffusion sampler for the M component (NN-M {a.model_m}), trained with m_target/train_m.py, '
                f'scale {s}.\nSettings: {vars(args)}\n')
    t0 = time.time()

    def stamp(msg):
        print(f'== {msg}  ({(time.time() - t0) / 60:.1f} min)', flush=True)

    # 1. MCMC
    path = os.path.join(save_dir, f'brdf_samples_emcee{IDX}.npy')
    if os.path.exists(path):
        samples = np.load(path)
        stamp(f'loaded MCMC samples {samples.shape}')
    else:
        target = nnm_target(a.model_m)
        torch.set_num_threads(8)
        samples = run_mcmc_m(target, nsteps=max(100, int(40000 * s)), burn_in=max(100, int(10000 * s)), progress=False)
        np.save(path, samples)
        stamp(f'MCMC done {samples.shape}; phi_i in ({math.degrees(samples[:, 1].min()):.1f}, '
              f'{math.degrees(samples[:, 1].max()):.1f}) deg')
    samples = torch.from_numpy(samples).to('cuda').float()

    # 2.-3. pretrain and diffusion (original stage functions, unchanged)
    if os.path.exists(os.path.join(save_dir, f'brdf_pretrain_network{IDX}.pth')):
        stamp('pretrain checkpoint found, skipped')
    else:
        bcs.pretrain_stage(args, samples, save_dir)
        stamp('pretrain done')
    bcs.diffusion_stage(args, samples, save_dir)
    stamp('diffusion done')
    del samples
    torch.cuda.empty_cache()

    # 4. rectify
    if os.path.exists(os.path.join(save_dir, f'brdf_rectify_network{IDX}.pth')):
        stamp('rectify checkpoint found, skipped')
    else:
        rectify_m(args, save_dir)
        stamp('rectify done')


if __name__ == '__main__':
    main()
