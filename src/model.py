"""
Conditional Adversarial Autoencoder (CAAE) for Face Aging
Based on: Zhang, Song, Qi - "Age Progression/Regression by Conditional Adversarial
Autoencoder" (CVPR 2017) - https://github.com/ZZUTK/Face-Aging-CAAE

Architecture pieces:
  Encoder            : face image (3x128x128)  -> latent code z (dim Z_DIM)
  Generator (Decoder) : z + age one-hot (+ gender one-hot) -> face image (3x128x128)
  Discriminator_Z     : forces the distribution of z to look like a prior (uniform)
  Discriminator_Img   : conditioned on age label, tells real faces from generated ones
"""
import torch
import torch.nn as nn

Z_DIM = 50
NUM_AGE_GROUPS = 10          # e.g. 0-10,11-20,...90+
IMG_SIZE = 128


def conv_block(in_c, out_c, k=5, s=2, p=2, bn=True):
    layers = [nn.Conv2d(in_c, out_c, k, s, p)]
    if bn:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def deconv_block(in_c, out_c, k=5, s=2, p=2, op=1, bn=True, act="relu"):
    layers = [nn.ConvTranspose2d(in_c, out_c, k, s, p, output_padding=op)]
    if bn:
        layers.append(nn.BatchNorm2d(out_c))
    if act == "relu":
        layers.append(nn.ReLU(inplace=True))
    elif act == "tanh":
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """128x128x3 -> Z_DIM latent vector"""
    def __init__(self, z_dim=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            conv_block(3, 64, bn=False),     # 64x64
            conv_block(64, 128),             # 32x32
            conv_block(128, 256),            # 16x16
            conv_block(256, 512),            # 8x8
            conv_block(512, 1024),           # 4x4
        )
        self.fc = nn.Linear(1024 * 4 * 4, z_dim)
        self.tanh = nn.Tanh()

    def forward(self, x):
        h = self.net(x)
        h = h.view(h.size(0), -1)
        z = self.tanh(self.fc(h))
        return z


class Generator(nn.Module):
    """z + age-one-hot (+ gender-one-hot) -> 128x128x3 image"""
    def __init__(self, z_dim=Z_DIM, num_age=NUM_AGE_GROUPS, num_gender=2):
        super().__init__()
        in_dim = z_dim + num_age + num_gender
        self.fc = nn.Linear(in_dim, 1024 * 4 * 4)
        self.net = nn.Sequential(
            deconv_block(1024, 512),                       # 8x8
            deconv_block(512, 256),                        # 16x16
            deconv_block(256, 128),                         # 32x32
            deconv_block(128, 64),                          # 64x64
            deconv_block(64, 3, bn=False, act="tanh"),       # 128x128
        )

    def forward(self, z, age_onehot, gender_onehot):
        x = torch.cat([z, age_onehot, gender_onehot], dim=1)
        h = self.fc(x).view(-1, 1024, 4, 4)
        return self.net(h)


class DiscriminatorZ(nn.Module):
    """Pushes the encoder's latent distribution toward a uniform prior."""
    def __init__(self, z_dim=Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 32), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(32, 16), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(16, 1),
        )

    def forward(self, z):
        return self.net(z)


class DiscriminatorImg(nn.Module):
    """Conditioned on age group: real vs. generated face."""
    def __init__(self, num_age=NUM_AGE_GROUPS, num_gender=2):
        super().__init__()
        self.conv = nn.Sequential(
            conv_block(3, 16, bn=False),   # 64x64
            conv_block(16, 32),            # 32x32
            conv_block(32, 64),            # 16x16
            conv_block(64, 128),           # 8x8
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 8 * 8 + num_age + num_gender, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 1),
        )

    def forward(self, img, age_onehot, gender_onehot):
        h = self.conv(img)
        h = h.view(h.size(0), -1)
        h = torch.cat([h, age_onehot, gender_onehot], dim=1)
        return self.fc(h)


def age_to_group(age: int, num_groups: int = NUM_AGE_GROUPS) -> int:
    """Map a raw age (0-116, UTKFace range) to one of `num_groups` bins."""
    bin_size = 100 // num_groups + 1
    group = min(age // bin_size, num_groups - 1)
    return int(group)
