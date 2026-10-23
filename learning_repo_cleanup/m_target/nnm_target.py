"""Target distribution for the multiple-scattering component M of Soh & Montazeri's yarn model (NN-M).

NN-M (neuralyarn network/model.py Model_M, 6 -> 21 -> 21 -> 21 -> 3, exp output) takes the incident and outgoing
directions as Cartesian unit vectors in the yarn shading frame (x = yarn tangent, z = surface normal, before the
fiber twist) and returns the RGB value that neuralyarn's eval() adds as the M part, i.e. the integrand per unit
solid angle of wo (it already contains the cosine factor, sec. 5.3 of the paper).

The diffusion pipeline works in the yarn chart (theta, phi) with
    x = sin theta,  y = cos theta cos phi,  z = cos theta sin phi,   d omega = cos theta d theta d phi
so the density to sample in the chart, proportional to the integrand, is
    p(theta_o, phi_o | wi)  ∝  Y(NN-M(wi, wo)) * cos(theta_o)          (Y: luminance)
Note: the Khungurn target used before (utils/mitsuba_brdf_yarn.khungurn_bsdf.eval) returns S * cos(theta_o), which
is the integrand per solid angle, and was used directly as the chart density, i.e. without this cos Jacobian.  That
does not bias the renderer (the PDF is computed exactly), it only makes the learned shape differ from the ideal one.

NN-M was trained only for wi.z > 0 (the RDM's incident hemisphere): eval() returns 0 for wi.z <= 0, so the MCMC must
draw wi in phi_i in (0, pi) (see mcmc_m.py).

Interface (same as khungurn_bsdf, so bsdf_correct_sampling.py can use it through bsdf_materials):
    eval(wi_tp, wo_tp)      -> (N,)   chart density (unnormalised): Y(NN-M) * cos(theta_o)
    eval_rgb(wi_tp, wo_tp)  -> (N, 3) integrand per solid angle (NN-M RGB), for rendering
"""
import math

import torch
import torch.nn as nn

LUM = (0.2126, 0.7152, 0.0722)


class Model_M(nn.Module):
    """Same layers as neuralyarn/network/model.py Model_M (copied to avoid importing neuralyarn's packages)."""

    def __init__(self):
        super().__init__()
        self.activation = torch.exp
        self.sequential = nn.Sequential(
            nn.Linear(6, 21), nn.PReLU(21),
            nn.Linear(21, 21), nn.PReLU(21),
            nn.Linear(21, 21), nn.PReLU(21),
            nn.Linear(21, 3)
        )

    def forward(self, x):
        return self.activation(self.sequential(x))


def yarn_to_cart(tp):
    theta, phi = tp[..., 0], tp[..., 1]
    return torch.stack([torch.sin(theta), torch.cos(theta) * torch.cos(phi), torch.cos(theta) * torch.sin(phi)], -1)


class nnm_target:
    def __init__(self, model_path, device='cpu', dtype=torch.float32, name='nnm'):
        self.name = name
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = Model_M()
        self.model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
        self.model = self.model.eval().to(self.device, dtype)
        self.lum = torch.tensor(LUM, dtype=dtype, device=self.device)

    @torch.no_grad()
    def eval_rgb(self, wi_tp, wo_tp):
        wi_tp = torch.as_tensor(wi_tp, dtype=self.dtype, device=self.device).reshape(-1, 2)
        wo_tp = torch.as_tensor(wo_tp, dtype=self.dtype, device=self.device).reshape(-1, 2)
        wi, wo = yarn_to_cart(wi_tp), yarn_to_cart(wo_tp)
        if wi.shape[0] == 1 and wo.shape[0] > 1:
            wi = wi.expand_as(wo)
        rgb = self.model(torch.cat([wi, wo], -1))
        return torch.where((wi[:, 2] > 0)[:, None], rgb, torch.zeros_like(rgb))

    @torch.no_grad()
    def eval(self, wi_tp, wo_tp):
        wo_tp = torch.as_tensor(wo_tp, dtype=self.dtype, device=self.device).reshape(-1, 2)
        y = self.eval_rgb(wi_tp, wo_tp) @ self.lum
        return y * torch.cos(wo_tp[:, 0]).clamp(min=0.0)


def chart_density_grid(target, wi_tp, n_theta=180, n_phi=360):
    """Normalised density of wo on a midpoint (theta, phi) grid (per unit chart area) for one wi, and the cell areas.
    Used to check MCMC histograms: probability of a cell = density * d theta * d phi."""
    t = (torch.arange(n_theta, dtype=torch.float64) + 0.5) / n_theta * math.pi - math.pi / 2
    p = (torch.arange(n_phi, dtype=torch.float64) + 0.5) / n_phi * 2 * math.pi - math.pi
    T, P = torch.meshgrid(t, p, indexing='ij')
    wo = torch.stack([T.reshape(-1), P.reshape(-1)], 1)
    d = target.eval(torch.as_tensor(wi_tp).reshape(1, 2), wo).double().cpu().reshape(n_theta, n_phi)
    cell = (math.pi / n_theta) * (2 * math.pi / n_phi)
    return d / (d.sum() * cell), cell
