"""SADL Supply Regularizer for the encoder representation.

SADL (Supply And Demand Loss, arXiv 2611.21596) compares the sample
variation that the projector output ``Z`` demands with the variation the
encoder output ``H`` can supply, and penalizes ``H`` only when supply falls
short:

    q = exp((1 - alpha) log(q_reg + eps) + alpha log(q_exc + eps))
                                              (demand, detached)
    k = min(k_exc, k_tr)                      (supply, gradient to H only)
    S = [log(q + eps) - log(k + eps)]_+^2

``q_reg = clip(1 - D(Z) / D(0), 0, 1)`` reads how well the Demand
Regularizer ``D`` (here SIGReg) is satisfied, ``q_exc`` and ``k_exc`` are
the excitation of ``Z`` and ``H``, and ``k_tr`` is the transmission from
``H`` to ``Z``. With several views per image, the excitation terms use the
mean over each image's views (the paper's image-mean variant) and the
transmission uses every view.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def excitation(u, gamma, eps):
    """Return the excitation ``F_exc(u)`` (Eq. 3) and the variation share.

    ``u`` holds ``N`` samples as rows. The covariance is normalized by the
    uncentered energy per coordinate, so the score drops both when a shared
    component dominates ``u`` and when the variation concentrates in a few
    directions. It lies in [0, 1] and is invariant to rescaling ``u``.
    The second output is the fraction of the energy carried by sample
    variation, ``tr(cov) / (d * energy)``.
    """
    num_samples, dim = u.shape
    centered = u - u.mean(dim=0)
    covariance = centered.T @ centered / num_samples
    # Uncentered energy per coordinate; it keeps its gradient.
    energy = u.square().mean().clamp_min(eps)
    identity = torch.eye(dim, device=u.device, dtype=u.dtype)
    logdet = torch.linalg.slogdet(identity + gamma * covariance / energy)[1]
    # At most N - 1 directions vary within a batch of N samples.
    rank = min(dim, num_samples - 1)
    score = logdet / (rank * math.log1p(gamma * dim / rank))
    share = covariance.diagonal().sum() / (dim * energy)
    return score.clamp(0.0, 1.0), share


def transmission(h, z, gamma, rho, eps):
    """Return the transmission ``F_tr(h, z)`` (Eqs. 4-5).

    Regularized canonical correlations between sample-aligned rows of
    ``h`` and ``z``. The ridge on each side is relative to that side's
    mean variance and keeps its gradient, which makes the score invariant
    to rescaling ``h``. Detach ``z`` before calling to route the gradient
    to ``h`` only.
    """
    num_samples, dim_h = h.shape
    dim_z = z.shape[1]
    h = h - h.mean(dim=0)
    z = z - z.mean(dim=0)
    cov_h = h.T @ h / num_samples
    cov_z = z.T @ z / num_samples
    cov_hz = h.T @ z / num_samples

    # Whiten both sides with Cholesky factors of the ridged covariances.
    eye_h = torch.eye(dim_h, device=h.device, dtype=h.dtype)
    eye_z = torch.eye(dim_z, device=z.device, dtype=z.dtype)
    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    chol_h = torch.linalg.cholesky(cov_h + rho * scale_h * eye_h)
    chol_z = torch.linalg.cholesky(cov_z + rho * scale_z * eye_z)
    whitened = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
    whitened = torch.linalg.solve_triangular(
        chol_z, whitened.T, upper=False
    ).T

    # The log-determinant only needs the smaller Gram matrix.
    if dim_z <= dim_h:
        gram = whitened.T @ whitened
    else:
        gram = whitened @ whitened.T
    identity = torch.eye(gram.size(0), device=h.device, dtype=h.dtype)
    logdet = torch.linalg.slogdet(identity + gamma * gram)[1]
    rank = min(dim_h, dim_z, num_samples - 1)
    return (logdet / (rank * math.log1p(gamma))).clamp(0.0, 1.0)


def effective_rank(u):
    """Entropy effective rank of the sample covariance of the rows of ``u``."""
    centered = u - u.mean(dim=0)
    eigenvalues = torch.linalg.eigvalsh(centered.T @ centered).clamp_min(0)
    probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    entropy = -torch.special.xlogy(probabilities, probabilities).sum()
    return entropy.exp()


class SADL(nn.Module):
    """One-sided Supply Regularizer ``S(H, sg(Z))`` with no parameters.

    Defaults follow the paper: SNR ``gamma = 9``, ridge ``rho = 1e-3``,
    demand interpolation ``alpha = 0.5`` and numerical floor ``eps = 1e-6``.
    """

    def __init__(self, gamma=9.0, rho=1e-3, alpha=0.5, eps=1e-6):
        super().__init__()
        self.gamma = gamma
        self.rho = rho
        self.alpha = alpha
        self.eps = eps

    def forward(self, h, z, demand, demand_at_zero):
        """Return the Supply Regularizer and detached diagnostics.

        ``h`` is the encoder output and ``z`` the projector output, both
        shaped ``(batch_size, num_views, dim)`` with matching rows.
        ``demand`` is the Demand Regularizer value ``D(Z)`` and
        ``demand_at_zero`` its value ``D(0)`` on an all-zero input of the
        same shape. ``z`` and the demand are detached here, so the
        gradient reaches only ``h``.
        """
        eps = self.eps
        # Log-determinants and Cholesky factors need FP32.
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            z = z.detach().float()

            # Demand: how well D is satisfied and how varied Z already is.
            with torch.no_grad():
                demand_ratio = demand.detach().float() / demand_at_zero
                q_reg = (1.0 - demand_ratio).clamp(0.0, 1.0)
                q_exc, _ = excitation(z.mean(dim=1), self.gamma, eps)
                q = torch.exp(
                    (1.0 - self.alpha) * torch.log(q_reg + eps)
                    + self.alpha * torch.log(q_exc + eps)
                )

            # Supply: the weaker of excitation and transmission of H.
            h_means = h.mean(dim=1)
            k_exc, share_h = excitation(h_means, self.gamma, eps)
            k_tr = transmission(
                h.flatten(0, 1), z.flatten(0, 1), self.gamma, self.rho, eps
            )
            k = torch.minimum(k_exc, k_tr)

            # Penalize only a supply deficit, in log space.
            loss = F.relu(torch.log(q + eps) - torch.log(k + eps)).square()

            with torch.no_grad():
                stats = {
                    "sadl/q_reg": q_reg,
                    "sadl/q_exc": q_exc,
                    "sadl/q": q,
                    "sadl/k_exc": k_exc.detach(),
                    "sadl/k_tr": k_tr.detach(),
                    "sadl/active": (k < q).float(),
                    "sadl/f_h": share_h.detach(),
                    "sadl/erank_h": effective_rank(h_means.detach()),
                }
        return loss, stats
