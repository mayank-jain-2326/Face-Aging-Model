"""
UTKFace dataset loader.

Download the dataset from: https://susanqq.github.io/UTKFace/
(or the Kaggle mirror: https://www.kaggle.com/datasets/jangedoo/utkface-new)

Filenames look like: [age]_[gender]_[race]_[date&time].jpg
  age    : 0-116
  gender : 0 = male, 1 = female
  race   : 0=White,1=Black,2=Asian,3=Indian,4=Other  (unused here)

Expected folder layout after download:
  data/UTKFace/*.jpg
"""
import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from model import NUM_AGE_GROUPS, age_to_group


class UTKFaceDataset(Dataset):
    def __init__(self, root_dir="data/UTKFace", img_size=128, num_age_groups=NUM_AGE_GROUPS):
        self.root_dir = root_dir
        self.num_age_groups = num_age_groups
        self.files = [f for f in os.listdir(root_dir) if f.lower().endswith(".jpg")]
        self.files = [f for f in self.files if self._parse(f) is not None]

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),   # -> [-1, 1] to match Tanh output
        ])

    @staticmethod
    def _parse(filename):
        try:
            parts = filename.split("_")
            age = int(parts[0])
            gender = int(parts[1])
            return age, gender
        except (IndexError, ValueError):
            return None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        age, gender = self._parse(fname)
        img = Image.open(os.path.join(self.root_dir, fname)).convert("RGB")
        img = self.transform(img)
        age_group = age_to_group(age, self.num_age_groups)
        return img, age_group, gender
