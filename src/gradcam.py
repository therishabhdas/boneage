"""Heatmaps for the best and worst validation predictions."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from data import Hands, load_table, make_transform, pad_to_square
from model import BoneAgeNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/kaggle/input")
    p.add_argument("--splits", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--out", default="gradcam.png")
    a = p.parse_args()

    df = load_table(a.data_dir, a.splits)
    tr = df[df.split == "train"]
    va = df[df.split == "val"].reset_index(drop=True)
    mean, std = tr.boneage.mean(), tr.boneage.std()
    ds = Hands(va, make_transform(a.size, "pad", False), mean, std)

    model = BoneAgeNet(pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(a.checkpoint, map_location="cuda"))

    preds = []
    with torch.no_grad():
        for x, s, _ in torch.utils.data.DataLoader(ds, 16, num_workers=4):
            preds += (model(x.cuda(), s.cuda()).cpu().squeeze(1) * std + mean).tolist()
    va["pred"] = preds
    order = (va.pred - va.boneage).abs().sort_values().index
    chosen = list(order[:4]) + list(order[-4:])

    saved = {}
    model.cnn.layer4.register_forward_hook(lambda m, i, o: saved.update(act=o))

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    for ax, i in zip(axes.flat, chosen):
        x, s, _ = ds[i]
        out = model(x[None].cuda(), s[None].cuda())
        grad = torch.autograd.grad(out.sum(), saved["act"])[0]
        cam = (grad.mean((2, 3), keepdim=True) * saved["act"]).sum(1, keepdim=True).abs()
        cam = torch.nn.functional.interpolate(cam, (a.size, a.size), mode="bilinear")[0, 0]
        cam = (cam / (cam.max() + 1e-8)).detach().cpu().numpy()

        r = va.loc[i]
        img = pad_to_square(Image.open(r.path).convert("L")).resize((a.size, a.size))
        ax.imshow(img, cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.35)
        ax.set_title(f"true {r.boneage:.0f}, predicted {r.pred:.0f} months")
        ax.axis("off")

    fig.suptitle("Top: best predictions. Bottom: worst predictions.")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("saved", a.out)


if __name__ == "__main__":
    main()