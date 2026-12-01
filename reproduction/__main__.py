"""Train, select on validation, and independently evaluate DinoFarmer."""
from __future__ import annotations

import argparse
from itertools import islice
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dinofarmer import DinoFarmer

from .data import CASES, Farmland, audit, manifest_id, sha256
from .metrics import BinarySegMetrics

PAPER_RANKS = dict(zip(CASES, (8, 16, 16, 4, 16, 4)))
RANKS = (0, 2, 4, 8, 16)
VARIANTS = {
    "full": dict(weighted=True, decoder_mode="ws_cascade", upsample_mode="dysample"),
    "baseline": dict(weighted=False, decoder_mode="up_only_last", upsample_mode="bilinear"),
    "wlma-only": dict(weighted=True, decoder_mode="up_only", upsample_mode="bilinear"),
    "wscd-only": dict(weighted=False, decoder_mode="ws_cascade_last", upsample_mode="dysample"),
}
WEIGHTS_SHA256 = "45172f209c9583c40538afc26b60a07033e6fcc2e8c30228338e6b2e932e7941"
LR = 1e-4
FORMAT = "dinofarmer-validation-v1"


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_weights(path: Path) -> None:
    if sha256(path) != WEIGHTS_SHA256:
        raise ValueError("Expected the DINOv3 ViT-L/16 safetensors listed in the README")


def require_cuda() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required")


def loader(args, split: str) -> DataLoader:
    return DataLoader(
        Farmland(args.data_root, args.case, split),
        batch_size=args.batch_size,
        num_workers=args.workers,
        drop_last=split == "train",
        shuffle=split == "train",
        pin_memory=True,
    )


def build_model(args, config) -> DinoFarmer:
    return DinoFarmer(
        weights_path=str(args.weights), paper_backbone=True,
        rank=config["rank"], **VARIANTS[config["variant"]],
    ).cuda()


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = logits.squeeze(1)
    target = target.float()
    probs = logits.sigmoid()
    inter = (probs * target).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = (1 - (2 * inter + 1) / (union + 1)).mean()
    return F.binary_cross_entropy_with_logits(logits, target) + dice


@torch.inference_mode()
def score(model, batches) -> dict:
    model.eval()
    metrics = BinarySegMetrics()
    for image, target in batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(image.cuda(non_blocking=True))["mask_logits"]
        if not logits.isfinite().all():
            raise FloatingPointError("Non-finite evaluation logits")
        metrics.update(logits.float(), target.cuda(non_blocking=True))
    return metrics.compute()


def checkpoint_keys(model) -> set[str]:
    return {k for k, p in model.named_parameters() if p.requires_grad} | {
        k for k, _ in model.named_buffers() if not k.startswith("backbone.model.")
    }


def completed_checkpoint(path: Path, config) -> str:
    completed = json.loads((path.parent / "completed.json").read_text())
    digest = sha256(path)
    if completed != {"epochs": config["epochs"], "format": FORMAT, "best_sha256": digest}:
        raise ValueError(f"Expected the best checkpoint from a completed run: {path}")
    return digest


def train(args, *, smoke=False) -> None:
    require_cuda()
    validate_weights(args.weights)
    # Training and model selection do not read the test images or masks.
    audit(args.data_root, args.case, ("train", "val"))
    rank = PAPER_RANKS[args.case] if args.rank is None else args.rank
    config = {
        "format": FORMAT,
        "case": args.case,
        "variant": args.variant,
        "rank": rank,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "base_lr": LR,
        "selection_split": "val",
        "selection_metric": "IoU",
        "manifest_sha256": manifest_id(args.case),
        "weights_sha256": WEIGHTS_SHA256,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
    }
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_loader, val_loader = loader(args, "train"), loader(args, "val")
    if not len(train_loader):
        raise ValueError("batch size exceeds the training split")
    model = build_model(args, config)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.05, betas=(0.9, 0.95))
    steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.05 * steps))
    if not smoke:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "config.json", config)
    best, step, history = -1.0, 0, []
    for epoch in range(1, (1 if smoke else args.epochs) + 1):
        model.train()
        model.backbone.eval()
        total_loss = 0.0
        start_step = step
        batches = islice(train_loader, 2) if smoke else train_loader
        for image, target in batches:
            ratio = step / warmup if step < warmup else (
                0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            )
            optimizer.param_groups[0]["lr"] = LR * ratio
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(image.cuda(non_blocking=True))["mask_logits"]
                loss = loss_fn(logits, target.cuda(non_blocking=True))
            if not loss.isfinite():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item()
            step += 1
        val = score(model, islice(val_loader, 1) if smoke else val_loader)
        record = {
            "epoch": epoch, "val": val, "train_loss": total_loss / (step - start_step),
            "steps": step,
        }
        print(json.dumps(record), flush=True)
        if smoke:
            return
        history.append(record)
        if val["IoU"] > best:
            best = val["IoU"]
            keys = checkpoint_keys(model)
            state = {k: v.cpu() for k, v in model.state_dict().items() if k in keys}
            tmp = args.output / "best.pt.tmp"
            torch.save({"model": state, "config": config, "epoch": epoch, "val": val}, tmp)
            tmp.replace(args.output / "best.pt")
            write_json(args.output / "best_validation.json", record)
        write_json(args.output / "history.json", history)
    write_json(args.output / "completed.json", {
        "epochs": args.epochs, "format": FORMAT,
        "best_sha256": sha256(args.output / "best.pt"),
    })


def evaluate(args) -> None:
    require_cuda()
    validate_weights(args.weights)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (
        config.get("format") != FORMAT or config.get("selection_split") != "val"
        or config["case"] != args.case or config["manifest_sha256"] != manifest_id(args.case)
        or config["weights_sha256"] != WEIGHTS_SHA256
    ):
        raise ValueError("Expected a completed validation-selected run for this case")
    digest = completed_checkpoint(args.checkpoint, config)
    audit(args.data_root, args.case, ("test",))
    model = build_model(args, config)
    if set(checkpoint["model"]) != checkpoint_keys(model):
        raise ValueError("Missing or unexpected trainable weights or decoder buffers")
    model.load_state_dict(checkpoint["model"], strict=False)
    result = {
        "case": args.case, "rank": config["rank"], "variant": config["variant"],
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_sha256": digest,
        "selection_split": "val", "val": checkpoint["val"],
        "test": score(model, loader(args, "test")),
    }
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps(result, indent=2))


def select_rank(args) -> None:
    rows = []
    common = None
    for rank in RANKS:
        path = args.runs / f"r{rank}"
        config = json.loads((path / "config.json").read_text())
        reference = {k: v for k, v in config.items() if k != "rank"}
        if common is None:
            common = reference
        if (
            reference != common or not (path / "best.pt").is_file()
            or config["case"] != args.case or config["rank"] != rank
            or config["format"] != FORMAT or config["selection_split"] != "val"
            or config["selection_metric"] != "IoU" or config["variant"] != "full"
        ):
            raise ValueError(f"Incompatible or incomplete rank run: {path}")
        completed_checkpoint(path / "best.pt", config)
        best = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if best["config"] != config or not math.isfinite(best["val"]["IoU"]):
            raise ValueError(f"Invalid validation checkpoint: {path}")
        rows.append((best["val"]["IoU"], -rank, path / "best.pt"))
    print(max(rows)[2])


def positive(value: str) -> int:
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "smoke", "train", "evaluate", "select-rank"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--case", required=True, choices=CASES)
        if name == "select-rank":
            cmd.add_argument("--runs", type=Path, required=True)
            continue
        cmd.add_argument("--data-root", type=Path, required=True)
        if name == "audit":
            continue
        cmd.add_argument("--weights", type=Path, required=True)
        cmd.add_argument("--batch-size", type=positive, default=1 if name == "smoke" else 4)
        cmd.add_argument("--workers", type=int, default=4)
        if name == "evaluate":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--output", type=Path)
        else:
            cmd.add_argument("--rank", type=int, choices=RANKS)
            cmd.add_argument("--variant", choices=VARIANTS, default="full")
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--epochs", type=positive, default=50)
            if name == "train":
                cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        print(json.dumps(audit(args.data_root, args.case, ("train", "val", "test"))))
    elif args.command == "select-rank":
        select_rank(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        train(args, smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
