# Face Aging Model — CAAE on UTKFace

Season of Code 2026 · Web and Coding Club, IIT Bombay
Mentee: Mayank Jain (24B0421) · Mentors: Ashwary Verma & Manvi Mehta

A PyTorch implementation of a **Conditional Adversarial Autoencoder (CAAE)** that takes a
face photo and re-renders it to look like a different age group, while trying to keep the
person's identity recognizable. Based on the architecture from
[Zhang, Song & Qi, CVPR 2017](https://github.com/ZZUTK/Face-Aging-CAAE), trained on
[UTKFace](https://susanqq.github.io/UTKFace/).


1. **Encoder** compresses a 128×128 face into a 50-dim latent vector `z` — this is meant to
   capture identity/appearance, independent of age.
2. **Generator** takes `z` plus a one-hot age-group (and gender) label and reconstructs a
   face — conditioning on age is what lets you re-generate the same identity at a different age.
3. **Discriminator_Z** is a small adversarial network that pushes the distribution of `z`
   values toward a simple uniform prior, so the latent space stays smooth and every point in
   it decodes to a plausible face.
4. **Discriminator_Img** is a conditional discriminator: given an image and an age label, it
   tries to tell real UTKFace photos apart from generator output — this is what pushes the
   generated faces to look photorealistic *for that age group*, not just close to the input.

Total loss = reconstruction loss (L1, weighted higher) + both adversarial losses.

## Repo structure

```
face-aging-caae/
├── src/
│   ├── model.py       # Encoder, Generator, DiscriminatorZ, DiscriminatorImg
│   ├── dataset.py      # UTKFace Dataset (parses age/gender from filenames)
│   ├── train.py        # training loop, saves checkpoints + sample grids each epoch
│   ├── inference.py    # age a single photo across all age groups (CLI)
│   └── app.py          # Streamlit demo app (upload photo -> pick age -> see result)
├── notebooks/
│   └── train_colab.ipynb   # Colab-ready training notebook (GPU)
├── checkpoints/         # trained model weights land here (.pt) - gitignored
├── data/                 # put the UTKFace folder here - gitignored
├── assets/               # sample outputs / figures for the report
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd face-aging-caae
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## 2. Train (use Google Colab for free GPU)

```bash
cd src
python train.py --epochs 50 --batch_size 64 --data_dir ../data/UTKFace
```

- Sample reconstructions are written to `assets/samples/epoch_XXX.png` every epoch — use these
  in your report/video to show progress.
- Checkpoints saved to `checkpoints/caae_epoch_XXX.pt`. Copy your best one to
  `checkpoints/caae_latest.pt` for the demo app to pick up.
- On a Colab T4 GPU, expect roughly 2-4 min/epoch depending on dataset size and batch size.
  50-100 epochs is a reasonable target for a recognizable result.

A ready-to-upload Colab notebook is in `notebooks/train_colab.ipynb`.

## 3. Try it on a single photo

```bash
python inference.py --checkpoint ../checkpoints/caae_latest.pt --image path/to/photo.jpg
```

## 4. Run the demo app locally

```bash
cd src
streamlit run app.py
```

Trained checkpoint available in this Drive folder: https://drive.google.com/drive/folders/190EI-IFFsG0pgYxuksu4TAeZRxcNX_ct?usp=sharing
