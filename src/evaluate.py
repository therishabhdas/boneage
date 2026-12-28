"""Validation MAE overall, by sex and by age group."""
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import Hands, load_table, make_transform
from model import BoneAgeNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/kaggle/input")
    p.add_argument("--splits", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--mode", choices=["crop", "pad"], default="pad")
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()

    df = load_table(a.data_dir, a.splits)
    tr = df[df.split == "train"]
    va = df[df.split == a.split].copy()
    mean, std = tr.boneage.mean(), tr.boneage.std()
    dl = DataLoader(Hands(va, make_transform(a.size, a.mode, False), mean, std),
                    32, num_workers=4)

    model = BoneAgeNet(pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cuda"))
    preds = []
    with torch.no_grad():
        for x, s, _ in dl:
            preds += (model(x.cuda(), s.cuda()).cpu().squeeze(1) * std + mean).tolist()

    va["error"] = (va.boneage - pd.Series(preds, index=va.index)).abs()
    va["sex"] = va.male.map({True: "male", False: "female"})
    va["years"] = pd.cut(va.boneage, [0, 60, 120, 180, 240], labels=["0-5", "5-10", "10-15", "15-20"])
    print("overall MAE:", round(va.error.mean(), 2))
    for col in ["sex", "years"]:
        print(va.groupby(col, observed=True).error.agg(["mean", "count"]).round(2))


if __name__ == "__main__":
    main()