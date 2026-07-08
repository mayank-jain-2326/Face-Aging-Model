"""
Load a trained checkpoint and age a single input face across all age groups.

Usage:
    python inference.py --checkpoint ../checkpoints/caae_epoch_049.pt --image path/to/face.jpg
"""
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image

from model import Encoder, Generator, NUM_AGE_GROUPS

AGE_GROUP_LABELS = [f"{i*10}-{i*10+9}" for i in range(NUM_AGE_GROUPS)]


def load_image(path, img_size=128):
    transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--gender", type=int, default=0, help="0=male, 1=female")
    parser.add_argument("--out", default="../assets/aged_output.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    E = Encoder().to(device); E.load_state_dict(ckpt["E"]); E.eval()
    G = Generator().to(device); G.load_state_dict(ckpt["G"]); G.eval()

    img = load_image(args.image).to(device)
    gender_oh = F.one_hot(torch.tensor([args.gender]), num_classes=2).float().to(device)

    with torch.no_grad():
        z = E(img)
        outputs = []
        for age_group in range(NUM_AGE_GROUPS):
            age_oh = F.one_hot(torch.tensor([age_group]), num_classes=NUM_AGE_GROUPS).float().to(device)
            out = G(z, age_oh, gender_oh)
            outputs.append(out.squeeze(0))

    grid = torch.stack(outputs) * 0.5 + 0.5   # back to [0,1]
    save_image(grid, args.out, nrow=NUM_AGE_GROUPS)
    print(f"Saved age-progression grid ({', '.join(AGE_GROUP_LABELS)}) to {args.out}")


if __name__ == "__main__":
    main()
