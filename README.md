# Face Aging Model — CAAE on UTKFace

Season of Code 2026 · Web and Coding Club, IIT Bombay
Mentee: Mayank Jain (24B0421) · Mentors: Ashvary Verma & Mansi Mehta

A PyTorch implementation of a **Conditional Adversarial Autoencoder (CAAE)** that takes a
face photo and re-renders it to look like a different age group, while trying to keep the
person's identity recognizable. Based on the architecture from
[Zhang, Song & Qi, CVPR 2017](https://github.com/ZZUTK/Face-Aging-CAAE), trained on
[UTKFace](https://susanqq.github.io/UTKFace/).

## How it works

```
                ┌───────────┐        z (latent code)        ┌─────────────┐
 input face ───▶│  Encoder  │──────────────────────────────▶│  Generator  │───▶ aged face
                └───────────┘                                 │ (+ age,     │
                      │                                       │  gender)    │
                      ▼                                       └─────────────┘
              ┌───────────────┐                                     │
              │ Discriminator │  forces z to match a uniform prior  │
              │      (Z)      │                                     ▼
              └───────────────┘                          ┌─────────────────────┐
                                                           │ Discriminator (Img) │
                                                           │ real vs. generated,  │
                                                           │ conditioned on age   │
                                                           └─────────────────────┘
```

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

## 1. Get the dataset

Download **UTKFace** (aligned & cropped version is easiest) from
https://susanqq.github.io/UTKFace/ or the Kaggle mirror
https://www.kaggle.com/datasets/jangedoo/utkface-new, then unzip so you have:

```
data/UTKFace/<lots of jpgs named like 25_0_0_20170116174525125.jpg>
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

This saves a strip showing the same face re-rendered across all age groups.

## 4. Run the demo app locally

```bash
cd src
streamlit run app.py
```

## Deployment (for your submission)

**Streamlit Community Cloud (recommended, free):**
1. Push this repo to GitHub. If checkpoints are large (>100MB), don't commit them — instead
   upload the trained `.pt` file to a GitHub Release or Hugging Face Hub and download it at
   app startup (see comment in `app.py`).
2. Go to https://share.streamlit.io → "New app" → select your repo/branch → main file path
   `src/app.py` → Deploy.
3. You'll get a public URL like `https://<your-app>.streamlit.app` — put this in your
   end-term report and demo it in your video.

**Alternative: Hugging Face Spaces** (also free, handles larger model files better) —
create a Space with the Streamlit SDK, push this repo to it.

## Results

See `assets/samples/` for reconstruction quality over training, and the end-term report for
qualitative example outputs and a discussion of identity-preservation quality across age
groups.

## Acknowledgements

- Architecture inspired by [ZZUTK/Face-Aging-CAAE](https://github.com/ZZUTK/Face-Aging-CAAE)
- Dataset: [UTKFace](https://susanqq.github.io/UTKFace/)
- Mentors: Ashvary Verma, Mansi Mehta — Web and Coding Club, IIT Bombay
