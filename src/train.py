"""
Training loop for the Face Aging CAAE.

Run (from the src/ folder, ideally on a Colab GPU runtime):
    python train.py --epochs 50 --batch_size 64 --data_dir ../data/UTKFace

Loss terms per the CAAE paper:
  1. Reconstruction loss   : L1(generated, real)               -> makes G+E an autoencoder
  2. Discriminator_Z loss  : adversarial, pushes E(x) -> uniform prior
  3. Discriminator_Img loss: adversarial, conditioned on age group, real vs. fake
"""
import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from model import Encoder, Generator, DiscriminatorZ, DiscriminatorImg, Z_DIM, NUM_AGE_GROUPS
from dataset import UTKFaceDataset


def one_hot(labels, num_classes, device):
    return F.one_hot(labels, num_classes=num_classes).float().to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../data/UTKFace")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--out_dir", default="../checkpoints")
    parser.add_argument("--sample_dir", default="../assets/samples")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = UTKFaceDataset(args.data_dir)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         num_workers=2, drop_last=True)
    print(f"Loaded {len(dataset)} images")

    E = Encoder().to(device)
    G = Generator().to(device)
    Dz = DiscriminatorZ().to(device)
    Dimg = DiscriminatorImg().to(device)

    opt_EG = torch.optim.Adam(list(E.parameters()) + list(G.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_Dz = torch.optim.Adam(Dz.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_Dimg = torch.optim.Adam(Dimg.parameters(), lr=args.lr, betas=(0.5, 0.999))

    bce = torch.nn.BCEWithLogitsLoss()

    for epoch in range(args.epochs):
        for i, (img, age_group, gender) in enumerate(loader):
            img = img.to(device)
            age_oh = one_hot(age_group, NUM_AGE_GROUPS, device)
            gender_oh = one_hot(gender, 2, device)
            bs = img.size(0)
            real_label = torch.ones(bs, 1, device=device)
            fake_label = torch.zeros(bs, 1, device=device)

            # ---- 1. Encode + reconstruct ----
            z = E(img)
            recon = G(z, age_oh, gender_oh)
            recon_loss = F.l1_loss(recon, img)

            # ---- 2. Discriminator_Z: real prior vs encoded z ----
            prior_z = torch.rand(bs, Z_DIM, device=device) * 2 - 1  # U[-1,1]
            dz_real = Dz(prior_z)
            dz_fake = Dz(z.detach())
            loss_dz = bce(dz_real, real_label) + bce(dz_fake, fake_label)
            opt_Dz.zero_grad(); loss_dz.backward(); opt_Dz.step()

            # ---- 3. Discriminator_Img: real vs generated, conditioned on age ----
            dimg_real = Dimg(img, age_oh, gender_oh)
            dimg_fake = Dimg(recon.detach(), age_oh, gender_oh)
            loss_dimg = bce(dimg_real, real_label) + bce(dimg_fake, fake_label)
            opt_Dimg.zero_grad(); loss_dimg.backward(); opt_Dimg.step()

            # ---- 4. Update Encoder+Generator (fool both discriminators + reconstruct) ----
            dz_fool = Dz(z)
            dimg_fool = Dimg(recon, age_oh, gender_oh)
            g_adv_loss = bce(dz_fool, real_label) + bce(dimg_fool, real_label)
            total_g_loss = recon_loss * 10.0 + g_adv_loss
            opt_EG.zero_grad(); total_g_loss.backward(); opt_EG.step()

            if i % 50 == 0:
                print(f"[Epoch {epoch}/{args.epochs}] Step {i}/{len(loader)} "
                      f"Recon: {recon_loss.item():.4f} Dz: {loss_dz.item():.4f} "
                      f"Dimg: {loss_dimg.item():.4f} G_adv: {g_adv_loss.item():.4f}")

        # Save sample reconstructions + checkpoint every epoch
        save_image(recon[:16] * 0.5 + 0.5, f"{args.sample_dir}/epoch_{epoch:03d}.png", nrow=4)
        torch.save({"E": E.state_dict(), "G": G.state_dict()},
                   f"{args.out_dir}/caae_epoch_{epoch:03d}.pt")

    print("Training complete. Checkpoints saved to", args.out_dir)


if __name__ == "__main__":
    main()
