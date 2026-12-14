"""Train one run (one norm kind, one seed). Results go to results/<run_name>/log.json.

Examples
  python train.py --norm derf --seed 0 --epochs 100 --lr 1e-3 --alpha0 0.5          # tuning / validation only
  python train.py --norm mix  --seed 0 --epochs 100 --lr 1e-3 --alpha0 0.5 --final_test   # final run
  python train.py --norm mix --fake --epochs 1 --max_steps 5                       # smoke test, no download

The test set is touched ONLY when --final_test is passed (after the protocol is frozen).
Runs resume automatically from results/<run_name>/ckpt.pt (useful when Colab disconnects).
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data import get_loaders
from src.models import NORM_KINDS, build_vit, norm_report


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--norm", default="derf", choices=list(NORM_KINDS))
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--embed_dim", type=int, default=192)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--alpha0", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05, help="weight decay on matrix weights only")
    p.add_argument("--warmup", type=int, default=5, help="warmup epochs")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--drop_path", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fake", action="store_true", help="random data smoke test")
    p.add_argument("--max_steps", type=int, default=0, help="limit steps per epoch (timing / smoke test)")
    p.add_argument("--final_test", action="store_true", help="evaluate on the test set at the end")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_resume", action="store_true")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def param_groups(model, wd):
    """Weight decay only on matrix weights. gamma, beta, alpha, s, phi, eta, kappa, biases, pos/cls
    embeddings all get weight_decay = 0 (for every method, including LayerNorm), so L2 decay cannot
    pull the mixture logits towards 0 and fake the null hypothesis."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name in ("pos_embed", "cls_token"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x)
        loss_sum += F.cross_entropy(out.float(), y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, correct / total


def main():
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (device.type == "cuda") and not a.no_amp
    set_seed(a.seed)

    name = f"{a.norm}_d{a.depth}_lr{a.lr:g}_a{a.alpha0:g}_s{a.seed}" + ("_fake" if a.fake else "")
    run_dir = Path(a.out_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt.pt"

    train_loader, val_loader, train_eval_loader, test_loader = get_loaders(
        a.data_root, a.batch_size, a.workers, fake=a.fake)
    model = build_vit(a.norm, a.depth, a.embed_dim, a.heads, alpha0=a.alpha0, drop_path=a.drop_path).to(device)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.999))
    steps_per_epoch = len(train_loader) if not a.max_steps else min(a.max_steps, len(train_loader))
    total_steps, warm_steps = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch

    def lr_lambda(step):
        if step < warm_steps:
            return (step + 1) / max(1, warm_steps)
        t = (step - warm_steps) / max(1, total_steps - warm_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    log = {"args": vars(a), "run_name": name, "epochs": [], "diverged": False,
           "n_params": sum(p.numel() for p in model.parameters()),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    start_epoch = 0
    if ckpt_path.exists() and not a.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        log, start_epoch = ck["log"], ck["epoch"]
        print(f"resumed {name} from epoch {start_epoch}")

    t_run = time.time()
    for epoch in range(start_epoch, a.epochs):
        model.train()
        t0, run_loss, n_seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader):
            if a.max_steps and step >= a.max_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
            loss = F.cross_entropy(out.float(), y, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt); scaler.update(); sched.step()
            run_loss += loss.item() * y.numel(); n_seen += y.numel()
            if not math.isfinite(run_loss):
                log["diverged"] = True
                break
        if log["diverged"]:
            print("DIVERGED (non-finite loss)")
            break
        val_loss, val_acc = evaluate(model, val_loader, device, amp)
        rec = {"epoch": epoch + 1, "train_loss": run_loss / max(1, n_seen), "val_loss": val_loss,
               "val_acc": val_acc, "epoch_time_s": time.time() - t0, "lr": sched.get_last_lr()[0],
               "last_grad_norm": float(gnorm)}
        log["epochs"].append(rec)
        print(json.dumps(rec))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "log": log}, ckpt_path)

    if not log["diverged"]:
        # eval-mode training loss on un-augmented training data (fitting vs generalization, as in Derf)
        log["eval_mode_train_loss"], log["eval_mode_train_acc"] = evaluate(model, train_eval_loader, device, amp)
        log["final_val_loss"], log["final_val_acc"] = evaluate(model, val_loader, device, amp)
        if a.final_test:
            log["test_loss"], log["test_acc"] = evaluate(model, test_loader, device, amp)
            print("TEST acc", log["test_acc"])
    log["norm_layers"] = norm_report(model)
    log["total_time_s"] = time.time() - t_run
    (run_dir / "log.json").write_text(json.dumps(log, indent=1))
    print("saved", run_dir / "log.json")


if __name__ == "__main__":
    main()
