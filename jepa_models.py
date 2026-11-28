"""LeJEPA model with its loss, optional SADL, and optional encoder features.

The projector and the LeJEPA loss follow the minimal example of the official
LeJEPA implementation (https://github.com/galilai-group/lejepa, CC BY-NC
4.0), with changes. The SADL term is reimplemented from the SADL paper
(https://arxiv.org/abs/2611.21596).
"""

import torch
from torch import nn
from torchvision.ops import MLP

from sadl import SADL


class LeJEPA(nn.Module):
    """Pull projected views toward their mean and regularize them with SIGReg.

    The vision encoder must return one feature vector per image and expose
    its output dimension through ``num_features``, as timm encoders do.

    Pass a configured SIGReg module that accepts projections shaped
    ``(num_views, batch_size, feature_dim)`` and returns a scalar loss
    averaged across views. Its buffers are registered as part of this model.

    The projector maps the encoder output to 512 dimensions, then through
    an MLP with two 2048-wide hidden layers to ``proj_dim`` dimensions.

    With ``sadl_coef > 0``, the SADL Supply Regularizer on the encoder
    output is added to the loss with that weight. With ``sadl_coef = 0``
    the loss is plain LeJEPA, and SADL only reports diagnostics.
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        sigreg: nn.Module,
        lamb: float = 0.01,
        sadl_coef: float = 0.0,
        proj_dim: int = 512,
    ):
        super().__init__()
        self.encoder = vision_encoder
        self.lamb = lamb
        self.sadl_coef = sadl_coef
        self.sadl = SADL()

        embed_dim = vision_encoder.num_features
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, 512, bias=True),
            MLP(
                in_channels=512,
                hidden_channels=[2048, 2048, proj_dim],
                norm_layer=nn.SyncBatchNorm,
            ),
        )
        self.sigreg = sigreg

    def forward(self, views: torch.Tensor, get_features: bool = False):
        """Return a loss dictionary for views shaped ``(B, V, C, H, W)``.

        The dictionary contains the weighted ``ssl_loss`` and its components,
        ``mse_loss`` (the mean squared distance of each view's projection to
        the mean over views), ``sigreg_loss`` and ``sadl_loss``, before
        weighting by ``lamb`` and ``sadl_coef``. These losses retain
        gradients, except ``sadl_loss`` when ``sadl_coef = 0``. Detached
        SADL diagnostics follow under ``sadl/...`` keys.

        With ``get_features=True``, return ``(losses, features)``. Features
        have shape ``(B * V, D)``, with each image's views adjacent.
        They retain gradients; detach them when training an online probe
        so the probe loss does not update the encoder.
        """
        batch_size, num_views = views.shape[:2]
        features = self.encoder(views.flatten(0, 1))
        projections = self.projector(features)
        projections = projections.reshape(batch_size, num_views, -1)

        # Keep the loss in FP32 even when Fabric autocasts the encoder.
        with torch.autocast(
            device_type=projections.device.type, enabled=False
        ):
            projections = projections.float()
            # Pull every view toward the mean over views (LeJEPA's center).
            centers = projections.mean(dim=1, keepdim=True)
            mse_loss = (projections - centers).square().mean()

            # SIGReg uses (views, batch, features) to keep views separate.
            sigreg_loss = self.sigreg(projections.transpose(0, 1))
            loss = (1 - self.lamb) * mse_loss + self.lamb * sigreg_loss

            # SADL on the encoder output. Features and projections are
            # both image-major, so their rows match after reshaping. With
            # sadl_coef = 0 it runs without gradients, for diagnostics only.
            use_sadl = self.sadl_coef > 0
            with torch.set_grad_enabled(torch.is_grad_enabled() and use_sadl):
                sadl_loss, sadl_stats = self.sadl(
                    features.reshape(batch_size, num_views, -1),
                    projections,
                    sigreg_loss,
                    self.sigreg.zero_reference(batch_size),
                )
            if use_sadl:
                loss = loss + self.sadl_coef * sadl_loss

        losses = {
            "ssl_loss": loss,
            "mse_loss": mse_loss,
            "sigreg_loss": sigreg_loss,
            "sadl_loss": sadl_loss,
            **sadl_stats,
        }
        if get_features:
            return losses, features
        return losses
