"""Generative adversarial network (GAN): generator and discriminator.

Notation
    B      : number of images in a batch
    z      : latent variables,             shape (B, latent_dim), z ~ N(0, I)
    x      : real images,                  shape (B, 1, 32, 32), values in [0, 1]
    G(z)   : generated images,             shape (B, 1, 32, 32), values in [0, 1]
    logits : outputs of the discriminator, shape (B,), one real number per image
    D(x)   : sigmoid(logit), the probability that the image x is real
"""

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


class Generator(nn.Module):
    def __init__(self):
        """Define the layers of the generator.

        The notebook creates the generator with `Generator()`, so every
        argument you add needs a default value.

        Must set `self.latent_dim` (int, at least 2): the dimension of z.
        """
        super().__init__()
        self.latent_dim = 64
        self.layers = nn.Sequential(
            nn.Linear(self.latent_dim, 160),
            nn.LeakyReLU(0.2),
            nn.Linear(160, 96 * 7 * 7, bias=False),
            nn.Unflatten(1, (96, 7, 7)),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.Conv2d(96, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.ConvTranspose2d(96, 64, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Tanh(),
            # The real examples are 28 x 28 digits resized to 32 x 32.
            nn.Upsample(size=(32, 32), mode="bilinear", align_corners=False),
        )
        self.averaged = AveragedModel(
            self.layers, multi_avg_fn=get_ema_multi_avg_fn(0.998), use_buffers=True
        )
        self.averaged.requires_grad_(False)

    def forward(self, z):
        """Generator: images G(z) generated from the latent variables z.

        Args:
            z: latent variables, shape (B, latent_dim).

        Returns:
            generated images, shape (B, 1, 32, 32), values in [0, 1].
        """
        network = self.layers if self.training else self.averaged
        return (network(z) + 1) * 0.5


class Discriminator(nn.Module):
    def __init__(self):
        """Define the layers of the discriminator.

        The notebook creates the discriminator with `Discriminator()`, so
        every argument you add needs a default value.
        """
        super().__init__()
        self.layers = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 32, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(32, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(64, 64, 3, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(64, 128, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            spectral_norm(nn.Conv2d(129, 128, 3, padding=1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            spectral_norm(nn.Linear(128 * 4 * 4, 1)),
        )

    def forward(self, x):
        """Discriminator: one logit per image.

        The logit is a real number: do not apply a sigmoid at the end. The
        probability that the image x is real is D(x) = sigmoid(logit).

        Args:
            x: real or generated images, shape (B, 1, 32, 32), values in [0, 1].

        Returns:
            logits, shape (B,).
        """
        features = self.layers(2 * x - 1)
        # Give the discriminator one feature measuring variation across examples.
        batch_std = (features.var(dim=0, unbiased=False) + 1e-8).sqrt().mean()
        std_channel = batch_std.expand(features.size(0), 1, *features.shape[-2:])
        return self.head(torch.cat((features, std_channel), dim=1)).squeeze(1)
