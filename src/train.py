"""Train the model and keep the checkpoint with the lowest validation MAE."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import Hands, load_table, make_transform
from model import BoneAgeNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/kaggle/input")
    p.add_argument("--splits", required=True)
    p.add_argument("--weights", help="local ResNet-50 .safetensors file")
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--mode", choices=["crop", "pad"], default="pad")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", default="best.pt")
    a = p.parse_args()

    torch.manual_seed(42)
    df = load_table(a.data_dir, a.splits)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    mean, std = tr.boneage.mean(), tr.boneage.std()
    train_dl = DataLoader(Hands(tr, make_transform(a.size, a.mode, True), mean, std),
                          a.batch, shuffle=True, num_workers=4)
    val_dl = DataLoader(Hands(va, make_transform(a.size, a.mode, False), mean, std),
                        a.batch, num_workers=4)

    model = BoneAgeNet(a.weights).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda")
    best = float("inf")

    for epoch in range(a.epochs):
        model.train()
        for x, s, y in train_dl:
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = nn.functional.l1_loss(model(x.cuda(), s.cuda()), y.cuda())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        err = 0.0
        with torch.no_grad():
            for x, s, y in val_dl:
                err += (model(x.cuda(), s.cuda()).cpu() - y).abs().sum().item() * std
        mae = err / len(va)
        print(epoch, round(mae, 2), flush=True)
        if mae < best:
            best = mae
            torch.save(model.state_dict(), a.out)
    print("best", round(best, 2))


if __name__ == "__main__":
    main()