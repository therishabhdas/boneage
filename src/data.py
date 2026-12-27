"""Loading, splitting and preprocessing for the RSNA bone age images."""
import glob
import os

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T


def load_table(data_dir, splits_csv):
    """Return the label table with 'path' and 'split' columns."""
    csv = glob.glob(f"{data_dir}/**/boneage-training-dataset.csv", recursive=True)[0]
    files = glob.glob(f"{data_dir}/**/boneage-training-dataset/**/*.png", recursive=True)
    paths = {int(os.path.basename(f)[:-4]): f for f in files}
    df = pd.read_csv(csv).merge(pd.read_csv(splits_csv), on="id", validate="one_to_one")
    df["path"] = df.id.map(paths)
    assert df.path.notna().all(), "some images are missing"
    return df


def pad_to_square(img):
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=0)


def make_transform(size, mode, train):
    """mode 'crop' cuts the long side off; 'pad' keeps the whole hand."""
    if mode == "pad":
        steps = [T.Lambda(pad_to_square), T.Resize((size, size))]
    else:
        steps = [T.Resize(size), T.CenterCrop(size)]
    if train:
        steps.append(T.RandomAffine(10, (0.05, 0.05), (0.9, 1.1)))
    steps += [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return T.Compose(steps)


class Hands(Dataset):
    def __init__(self, df, transform, mean, std):
        self.df = df.reset_index(drop=True)
        self.transform, self.mean, self.std = transform, mean, std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = self.transform(Image.open(r.path).convert("RGB"))
        male = torch.tensor([float(r.male)])
        target = torch.tensor([(r.boneage - self.mean) / self.std], dtype=torch.float32)
        return img, male, target