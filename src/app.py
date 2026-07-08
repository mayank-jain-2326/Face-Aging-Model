"""
Streamlit demo for the Face Aging CAAE.

Run locally:
    streamlit run app.py

Deploy free on Streamlit Community Cloud:
    1. Push this repo to GitHub (checkpoints/*.pt included, or hosted separately - see README).
    2. Go to https://share.streamlit.io -> New app -> pick this repo -> main file: src/app.py
    3. Done - you get a public URL to put in your SoC video/report.
"""
import io
import torch
import torch.nn.functional as F
import streamlit as st
from PIL import Image
import torchvision.transforms as T

from model import Encoder, Generator, NUM_AGE_GROUPS

st.set_page_config(page_title="Face Aging (CAAE)", page_icon="🧓", layout="centered")

CHECKPOINT_PATH = "../checkpoints/caae_latest.pt"
AGE_GROUP_LABELS = [f"{i*10}-{i*10+9}" for i in range(NUM_AGE_GROUPS)]


@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    E = Encoder().to(device); E.load_state_dict(ckpt["E"]); E.eval()
    G = Generator().to(device); G.load_state_dict(ckpt["G"]); G.eval()
    return E, G, device


def preprocess(image: Image.Image, img_size=128):
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


def tensor_to_pil(t):
    t = (t.clamp(-1, 1) * 0.5 + 0.5).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((t * 255).astype("uint8"))


st.title("🧓 Face Aging Model")
st.caption("Season of Code · Web and Coding Club, IIT Bombay — CAAE trained on UTKFace")

uploaded = st.file_uploader("Upload a clear, front-facing photo", type=["jpg", "jpeg", "png"])
gender = st.radio("Gender (helps the model condition correctly)", ["Male", "Female"], horizontal=True)
target_group = st.select_slider("Target age group", options=list(range(NUM_AGE_GROUPS)),
                                 format_func=lambda i: AGE_GROUP_LABELS[i])

if uploaded is not None:
    image = Image.open(io.BytesIO(uploaded.read()))
    st.image(image, caption="Input", width=200)

    if st.button("Generate aged face"):
        try:
            E, G, device = load_models()
        except FileNotFoundError:
            st.error(
                "No trained checkpoint found at "
                f"`{CHECKPOINT_PATH}`. Train the model first (see README) or "
                "download a released checkpoint and place it there."
            )
            st.stop()

        img_tensor = preprocess(image).to(device)
        gender_idx = 0 if gender == "Male" else 1
        gender_oh = F.one_hot(torch.tensor([gender_idx]), num_classes=2).float().to(device)
        age_oh = F.one_hot(torch.tensor([target_group]), num_classes=NUM_AGE_GROUPS).float().to(device)

        with torch.no_grad():
            z = E(img_tensor)
            out = G(z, age_oh, gender_oh)

        st.image(tensor_to_pil(out), caption=f"Aged to {AGE_GROUP_LABELS[target_group]}", width=200)
else:
    st.info("Upload a photo to get started.")
