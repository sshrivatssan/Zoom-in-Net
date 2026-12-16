import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib

from crops import CropPairs, read_cache, sha256
from dataset import EyePACSPairs, load_official_splits, prepare_public_validation
from model import GRADES, ANet, CNet, MNet, frozen_features
from utils import EpochProgress, qwk, save_checkpoint

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import cohen_kappa_score
from torch import nn
from torch.utils.data import DataLoader

GRADE_NAMES = ("No DR", "Mild", "Moderate", "Severe", "Proliferative DR")


# Run one M-Net training or validation epoch and return loss and QWK.
def mnet_epoch(
    model,
    loader,
    device,
    loss_fn,
    progress,
    *,
    offset=0,
    optimizer=None,
    scheduler=None,
    accumulation=1,
):
    training = optimizer is not None
    model.train(training)
    if training:
        for module in model.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
    phase = "Train" if training else "Validation"
    total_batches = len(loader)
    progress.show(offset, phase)
    total_loss = 0.0
    targets, predictions = [], []

    with torch.set_grad_enabled(training):
        for batch, (images, grades) in enumerate(loader, start=1):
            if training and (batch - 1) % accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
                first_pair = (batch - 1) * loader.batch_size
                group_pairs = min(
                    accumulation * loader.batch_size, len(loader.dataset) - first_pair
                )
                group_eyes = 2 * group_pairs

            images = images.to(device, non_blocking=True)
            grades = grades.to(device, non_blocking=True).flatten()
            logits = model(images).flatten(0, 1)
            loss = loss_fn(logits, grades).mean()
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                raise FloatingPointError(
                    f"{phase} batch {batch}/{total_batches}: loss={batch_loss}"
                )

            if training:
                (loss * (grades.numel() / group_eyes)).backward()
                if batch % accumulation == 0 or batch == total_batches:
                    try:
                        nn.utils.clip_grad_norm_(
                            model.parameters(), math.inf, error_if_nonfinite=True
                        )
                    except RuntimeError as error:
                        raise FloatingPointError(
                            f"Train batch {batch}: invalid gradient norm"
                        ) from error
                    optimizer.step()
                    scheduler.step()

            total_loss += batch_loss * grades.numel()
            targets.extend(grades.tolist())
            predictions.extend(logits.detach().argmax(dim=1).tolist())

            if batch == 1 or batch % progress.log_every == 0 or batch == total_batches:
                progress.show(offset + batch, phase)

    qwk = cohen_kappa_score(
        targets, predictions, labels=list(range(5)), weights="quadratic"
    )
    print(
        f"\n{phase} predicted grades 0–4: {[predictions.count(i) for i in range(5)]}",
        flush=True,
    )
    return total_loss / len(targets), float(qwk)


# Set up M-Net training, resume if requested and save checkpoints and curves.
def train_mnet(argv):
    from visualize import mnet_curves
    parser = argparse.ArgumentParser(description="Train mnet")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", type=Path, default=Path(r"."))
    parser.add_argument("--output", type=Path, default=Path("outputs/mnet_10k_gamma03"))
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Total epoch target, including resumed epochs.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Patient pairs per mini-batch."
    )
    parser.add_argument("--accumulation-steps", type=int, default=12)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--lr-step", type=int, default=5000)
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    check_mode = parser.add_mutually_exclusive_group()
    check_mode.add_argument(
        "--overfit-check",
        action="store_true",
        help="Fit a fixed small sample and evaluate on that same sample.",
    )
    check_mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Check a few real batches without saving.",
    )
    check_mode.add_argument(
        "--pilot",
        action="store_true",
        help="Run a short real-data training experiment without saving.",
    )
    parser.add_argument(
        "--patience", type=int, default=4, help="Zero disables early stopping."
    )
    parser.add_argument(
        "--resume", type=Path, help="Path to last_mnet.pt from this script."
    )
    parser.add_argument(
        "--train-dir",
        type=Path,
        help="Training images. Prefers ROOT/train_492, then ROOT/train.",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        help="Public images: pass the prepared val_492 folder or raw test. Defaults to ROOT/test.",
    )
    parser.add_argument(
        "--train-labels", type=Path, help="Defaults to ROOT/trainLabels.csv."
    )
    parser.add_argument(
        "--solution", type=Path, help="Defaults to ROOT/retinopathy_solution.csv."
    )
    parser.add_argument(
        "--check-split",
        action="store_true",
        help="Verify labels and image paths without training.",
    )
    args = parser.parse_args(argv)
    if (
        min(
            args.epochs,
            args.batch_size,
            args.accumulation_steps,
            args.log_every,
            args.lr_step,
        )
        < 1
    ):
        parser.error(
            "Epochs, batch size, accumulation, log interval and LR step must be positive."
        )
    if (
        args.patience < 0
        or not (
            math.isfinite(args.backbone_lr)
            and math.isfinite(args.head_lr)
            and min(args.backbone_lr, args.head_lr) > 0
        )
        or not 0 < args.lr_gamma <= 1
    ):
        parser.error("Use nonnegative patience, positive LR, and gamma in (0, 1].")

    quick_check = (
        args.smoke_test or args.pilot or args.overfit_check or args.check_split
    )
    if quick_check and args.resume is not None:
        parser.error("Quick checks start from ImageNet weights. Omit --resume.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = dict(
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        lr_step=args.lr_step,
        lr_gamma=args.lr_gamma,
        root=str(args.root.resolve()),
        device=device.type,
        precision="fp32",
        loss="inverse_sqrt_frequency",
        frozen_bn=True,
    )
    train_dir = args.train_dir or args.root / "train_492"
    if args.train_dir is None and not train_dir.is_dir():
        train_dir = args.root / "train"
    train_preprocessed = train_dir.name.casefold() == "train_492"
    test_dir = args.test_dir or args.root / "test"
    labels = args.train_labels or args.root / "trainLabels.csv"
    if labels.is_dir():
        labels /= "trainLabels.csv"
    solution = args.solution or args.root / "retinopathy_solution.csv"
    settings.update(
        split="eyepacs_kaggle_train_public",
        train_dir=str(train_dir.resolve()),
        test_dir=str(test_dir.resolve()),
        labels=str(labels.resolve()),
        solution=str(solution.resolve()),
    )
    latest = args.output / "last_mnet.pt"
    if (
        not quick_check
        and args.resume is None
        and any(
            (args.output / name).exists()
            for name in ("last_mnet.pt", "best_mnet.pt", "history.csv")
        )
    ):
        parser.error(
            "Output already contains a run. Use --resume or choose a new --output."
        )
    if args.resume is not None and args.resume.resolve() != latest.resolve():
        parser.error(
            "Set --output to the folder containing the last_mnet.pt you want to resume."
        )
    checkpoint = (
        None
        if args.resume is None
        else torch.load(args.resume, map_location="cpu", weights_only=True)
    )
    if checkpoint is not None and checkpoint.get("settings") != settings:
        parser.error(
            "Use last_mnet.pt from this script and keep the same dataset and training settings."
        )

    random.seed(42)
    torch.manual_seed(42)
    train_pairs, val_pairs = load_official_splits(train_dir, test_dir, labels, solution)
    print(
        f"Kaggle split: {len(train_pairs):,} Train pairs | {len(val_pairs):,} Public validation pairs"
    )
    if args.check_split:
        return
    grade_counts = Counter(grade for pair in train_pairs for _, grade in pair)
    counts = [grade_counts[grade] for grade in range(5)]
    if any(count == 0 for count in counts):
        raise ValueError(
            f"Training split must contain all five grades. Counts: {counts}"
        )

    weights = [1 / math.sqrt(count) for count in counts]
    average_weight = sum(
        count * weight for count, weight in zip(counts, weights)
    ) / sum(counts)
    weights = [weight / average_weight for weight in weights]
    print(f"Training labels per grade 0–4: {counts}", flush=True)
    print(
        f"Loss weights per grade 0–4: {[round(weight, 3) for weight in weights]}",
        flush=True,
    )

    if args.smoke_test or args.pilot:
        sampler = random.Random(42)
        train_limit = (
            args.batch_size * args.accumulation_steps if args.smoke_test else 512
        )
        train_count = min(len(train_pairs), train_limit)
        train_pairs = sampler.sample(train_pairs, train_count)
        val_pairs = sampler.sample(
            val_pairs, min(len(val_pairs), 32 if args.smoke_test else 256)
        )
        args.epochs = 1
        print(
            f"Checking {len(train_pairs)} training and {len(val_pairs)} validation pairs in FP32.",
            flush=True,
        )

    if args.overfit_check:
        shuffled_pairs = random.Random(42).sample(train_pairs, len(train_pairs))
        selected = {
            next(
                i
                for i, pair in enumerate(shuffled_pairs)
                if any(grade == target for _, grade in pair)
            )
            for target in range(5)
        }
        selected.update(i for i in range(min(len(shuffled_pairs), 48)))
        train_pairs = [shuffled_pairs[i] for i in sorted(selected)]
        val_pairs = train_pairs
        args.epochs = min(args.epochs, 4)
        args.accumulation_steps = 1
        print(
            "Overfit check: evaluation reuses training pairs. No held-out score.",
            flush=True,
        )

    print(
        f"Training images: {train_dir} (already preprocessed: {train_preprocessed})",
        flush=True,
    )
    if args.overfit_check:
        val_preprocessed = train_preprocessed
    else:
        if test_dir.name.casefold() != "val_492":
            val_pairs = prepare_public_validation(
                val_pairs, test_dir.parent / "val_492"
            )
        val_preprocessed = True

    options = dict(
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        EyePACSPairs(
            train_pairs,
            training=not args.overfit_check,
            preprocessed=train_preprocessed,
        ),
        shuffle=True,
        **options,
    )
    val_loader = DataLoader(
        EyePACSPairs(val_pairs, preprocessed=val_preprocessed), **options
    )

    updates = math.ceil(len(train_loader) / args.accumulation_steps)
    print(
        f"Device: {device} | {len(train_pairs):,} train pairs | {len(val_pairs):,} validation pairs",
        flush=True,
    )
    print(
        f"{args.batch_size} pair(s) per batch | accumulate {args.accumulation_steps} batches | "
        f"up to {updates:,} optimizer updates per epoch",
        flush=True,
    )
    print("Loading M-Net...", flush=True)
    model = MNet(pretrained=checkpoint is None).to(device)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device), reduction="none"
    )
    head = list(model.projection.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.SGD(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": head, "lr": args.head_lr},
        ],
        lr=args.backbone_lr,
        momentum=0.9,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )

    start_epoch, best_epoch, stale_epochs = 1, None, 0
    history, best_qwk = [], -math.inf
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        history, best_qwk = checkpoint["history"], checkpoint["best_qwk"]
        best_epoch, stale_epochs = checkpoint["best_epoch"], checkpoint["stale_epochs"]
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > args.epochs:
            parser.error("--epochs must exceed the checkpoint's completed epoch count.")
        print(f"Resuming at epoch {start_epoch}.", flush=True)

    if not quick_check:
        args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = perf_counter()
        progress = EpochProgress(
            epoch, args.epochs, len(train_loader) + len(val_loader), args.log_every
        )
        try:
            train_loss, train_qwk = mnet_epoch(
                model,
                train_loader,
                device,
                loss_fn,
                progress,
                optimizer=optimizer,
                scheduler=scheduler,
                accumulation=args.accumulation_steps,
            )
            val_loss, val_qwk = mnet_epoch(
                model, val_loader, device, loss_fn, progress, offset=len(train_loader)
            )
        finally:
            print(flush=True)
        if quick_check:
            evaluation = (
                "Smoke test passed"
                if args.smoke_test
                else ("Same-sample" if args.overfit_check else "Held-out pilot")
            )
            print(
                f"{evaluation} epoch {epoch}: loss {val_loss:.4f} | QWK {val_qwk:.4f}",
                flush=True,
            )
            continue
        if not math.isfinite(val_qwk):
            raise FloatingPointError(
                "Validation QWK is undefined. Check the validation labels and predictions."
            )
        elapsed = perf_counter() - started
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_qwk=train_qwk,
                val_qwk=val_qwk,
                lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[1]["lr"],
                seconds=round(elapsed, 2),
            )
        )
        print(
            f"Epoch {epoch}: {elapsed / 60:.1f} min | "
            f"train/val loss {train_loss:.4f}/{val_loss:.4f} | "
            f"train/val QWK {train_qwk:.4f}/{val_qwk:.4f}",
            flush=True,
        )

        if val_qwk > best_qwk:
            best_qwk, best_epoch, stale_epochs = val_qwk, epoch, 0
            save_checkpoint(
                dict(model=model.state_dict(), epoch=epoch, val_qwk=val_qwk),
                args.output / "best_mnet.pt",
            )
        else:
            stale_epochs += 1

        save_checkpoint(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                history=history,
                best_qwk=best_qwk,
                best_epoch=best_epoch,
                stale_epochs=stale_epochs,
                epoch=epoch,
                settings=settings,
            ),
            latest,
        )
        with (args.output / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        mnet_curves(history, args.output / "training_curves.png", best_epoch)
        if args.patience and stale_epochs >= args.patience:
            print("Early stopping: validation QWK has not improved.")
            break


# Run one A-Net epoch using frozen M-Net features and combined class scores.
def anet_epoch(
    mnet,
    anet,
    loader,
    device,
    loss_fn,
    progress,
    offset=0,
    optimizer=None,
    scheduler=None,
    accumulation=12,
):
    training = optimizer is not None
    anet.train(training)
    phase = "Train" if training else "Validation"
    total_loss = 0.0
    actual, combined, global_only = [], [], []
    progress.show(offset, phase)

    with torch.set_grad_enabled(training):
        for step, (images, grades) in enumerate(loader, 1):
            if training and (step - 1) % accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
                group_size = min(accumulation, len(loader) - step + 1)

            targets = grades.flatten().to(device, non_blocking=True)
            features, mnet_logits = frozen_features(
                mnet, images.to(device, non_blocking=True)
            )
            anet_scores, _ = anet(features)
            logits = mnet_logits + anet_scores
            loss = loss_fn(logits, targets).mean()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(
                    f"{phase} batch {step}: non-finite loss {value}"
                )

            if training:
                (loss / group_size).backward()
                if step % accumulation == 0 or step == len(loader):
                    nn.utils.clip_grad_norm_(
                        anet.parameters(), math.inf, error_if_nonfinite=True
                    )
                    optimizer.step()
                    scheduler.step()

            total_loss += value * targets.numel()
            actual.extend(grades.flatten().tolist())
            combined.extend(logits.detach().argmax(dim=1).tolist())
            if not training:
                global_only.extend(mnet_logits.argmax(dim=1).tolist())

            if step == 1 or step % progress.log_every == 0 or step == len(loader):
                progress.show(offset + step, phase)

    qwk = float(
        cohen_kappa_score(actual, combined, labels=list(range(5)), weights="quadratic")
    )
    baseline = None
    if not training:
        baseline = float(
            cohen_kappa_score(
                actual, global_only, labels=list(range(5)), weights="quadratic"
            )
        )
    counts = Counter(combined)
    print(
        f"\n{phase} predictions for grades 0–4: {[counts[g] for g in range(5)]}",
        flush=True,
    )
    return total_loss / len(actual), qwk, baseline


@torch.no_grad()
# Save score, attention and gated maps for one validation eye.
def save_maps(mnet, anet, example, patient_paths, device, path):
    anet.eval()
    images, grades = example
    features, logits = frozen_features(mnet, images.unsqueeze(0).to(device))
    scores, maps = anet(features)
    eye = int(grades.argmax().item())
    grade = int(grades[eye].item())
    predicted = int((logits + scores)[eye].argmax().item())
    fig, axes = plt.subplots(3, 5, figsize=(13, 7.5), layout="constrained")
    fig.suptitle(
        f"{patient_paths[eye][0].stem} | True grade {grade} | "
        f"M-Net + A-Net predicted grade {predicted}"
    )
    for row, (name, values) in enumerate(
        zip(("Score S", "Attention A", "Gated G"), maps)
    ):
        values = values[eye].cpu()
        limit = max(values.abs().max().item(), 1e-8)
        for grade_index, axis in enumerate(axes[row]):
            heatmap = axis.imshow(
                values[grade_index],
                interpolation="nearest",
                vmax=limit,
                vmin=0 if row == 1 else -limit,
                cmap="viridis" if row == 1 else "RdBu_r",
            )
            axis.set(xticks=[], yticks=[])
            if grade_index == 0:
                axis.set_ylabel(name)
            if row == 0:
                axis.set_title(f"Grade {grade_index}\n{GRADE_NAMES[grade_index]}")
            if row == 2:
                axis.set_xlabel(f"Sum = {scores[eye, grade_index].item():+.3f}")
        fig.colorbar(heatmap, ax=axes[row].tolist(), shrink=0.8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# Plot A-Net training and validation loss and QWK, marking the best epoch.
def anet_curves(history, path, best_epoch):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric, label in zip(
        axes,
        ("loss", "qwk"),
        ("Class-weighted cross-entropy", "Quadratic weighted kappa"),
    ):
        for split in ("train", "val"):
            axis.plot(
                epochs,
                [row[f"{split}_{metric}"] for row in history],
                marker="o",
                label={"train": "Training", "val": "Validation"}[split],
            )
        axis.axvline(
            best_epoch, color="gray", linestyle="--", label="Best validation QWK"
        )
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.2)
    axes[1].axhline(
        history[0]["mnet_val_qwk"],
        color="black",
        linestyle=":",
        label="Frozen M-Net validation QWK",
    )
    for axis in axes:
        axis.legend()
    fig.savefig(path, dpi=220)
    plt.close(fig)


# Train A-Net with M-Net frozen and save checkpoints, maps and curves.
def train_anet(argv):
    parser = argparse.ArgumentParser(description="Train anet")
    parser.add_argument("--root", type=Path, default=Path(r"."))
    parser.add_argument("--train-dir", type=Path, help="Defaults to ROOT/train_492.")
    parser.add_argument(
        "--test-dir",
        type=Path,
        help="Prepared public validation images. Defaults to ROOT/val_492.",
    )
    parser.add_argument(
        "--train-labels", type=Path, help="Defaults to ROOT/trainLabels.csv."
    )
    parser.add_argument(
        "--solution", type=Path, help="Defaults to ROOT/retinopathy_solution.csv."
    )
    parser.add_argument(
        "--mnet-checkpoint",
        type=Path,
        default=Path("outputs/mnet_10k_gamma03/best_mnet.pt"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/anet_from_mnet_10k_gamma03")
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help="Initial LR for the trainable A-Net only.",
    )
    parser.add_argument(
        "--lr-step", type=int, default=20_000, help="Optimizer updates per LR decay."
    )
    parser.add_argument(
        "--lr-gamma", type=float, default=0.1, help="LR multiplier at each decay."
    )
    parser.add_argument("--accumulation-steps", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 0 or args.workers < 0:
        parser.error("Use a positive epoch count and nonnegative patience and workers.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive.")
    if min(args.lr_step, args.accumulation_steps) < 1 or not 0 < args.lr_gamma <= 1:
        parser.error(
            "Use positive LR step and accumulation counts and an LR gamma in (0, 1]."
        )
    if not args.smoke_test and args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory for the new A-Net run.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dir = args.train_dir or args.root / "train_492"
    test_dir = args.test_dir or args.root / "val_492"
    labels = args.train_labels or args.root / "trainLabels.csv"
    if labels.is_dir():
        labels /= "trainLabels.csv"
    solution = args.solution or args.root / "retinopathy_solution.csv"
    for directory in (train_dir, test_dir):
        if not directory.is_dir():
            parser.error(f"Prepared image directory does not exist: {directory}")
    if train_dir.resolve() == test_dir.resolve():
        parser.error(
            "Training and public validation require separate image directories."
        )
    train_pairs, val_pairs = load_official_splits(train_dir, test_dir, labels, solution)
    print(
        f"Official Kaggle train: {train_dir} | public validation: {test_dir}",
        flush=True,
    )
    counts = Counter(grade for pair in train_pairs for _, grade in pair)
    if any(counts[grade] == 0 for grade in range(5)):
        raise ValueError(f"Training split must contain all five grades: {counts}")
    weights = torch.tensor([counts[g] ** -0.5 for g in range(5)], device=device)
    frequencies = torch.tensor([counts[g] for g in range(5)], device=device)
    weights /= (weights * frequencies).sum() / frequencies.sum()

    mnet = MNet(pretrained=False).to(device)
    checkpoint = torch.load(args.mnet_checkpoint, map_location="cpu", weights_only=True)
    mnet.load_state_dict(checkpoint["model"])
    mnet.requires_grad_(False).eval()
    anet = ANet().to(device)
    optimizer = torch.optim.SGD(anet.parameters(), lr=args.lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=args.lr_gamma
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="none")

    if args.smoke_test:
        train_pairs, val_pairs = train_pairs[:12], val_pairs[:32]
    options = dict(
        batch_size=1,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(
        EyePACSPairs(train_pairs, training=True, preprocessed=True),
        shuffle=True,
        **options,
    )
    val_data = EyePACSPairs(val_pairs, preprocessed=True)
    val_loader = DataLoader(val_data, **options)
    example_index = next(
        (index for index, pair in enumerate(val_pairs) if any(g >= 2 for _, g in pair)),
        0,
    )
    epochs = 1 if args.smoke_test else args.epochs
    print(
        f"{device} | Frozen M-Net epoch {checkpoint.get('epoch', 'unknown')} | "
        f"{len(train_pairs):,} train and {len(val_pairs):,} validation pairs",
        flush=True,
    )
    print(
        f"SGD momentum 0.9 | A-Net LR {args.lr:g}, decay ×{args.lr_gamma:g} "
        f"every {args.lr_step:,} updates | {args.accumulation_steps} mini-batches/update",
        flush=True,
    )
    print("Public validation compares M-Net alone and M-Net + A-Net.", flush=True)

    history = []
    best_qwk, best_epoch, stale = -math.inf, None, 0
    for epoch in range(1, epochs + 1):
        progress = EpochProgress(epoch, epochs, len(train_loader) + len(val_loader), 10)
        train_loss, train_qwk, _ = anet_epoch(
            mnet,
            anet,
            train_loader,
            device,
            loss_fn,
            progress,
            optimizer=optimizer,
            scheduler=scheduler,
            accumulation=args.accumulation_steps,
        )
        val_loss, val_qwk, baseline = anet_epoch(
            mnet, anet, val_loader, device, loss_fn, progress, offset=len(train_loader)
        )
        print(
            f"Epoch {epoch} | Train loss {train_loss:.4f} QWK {train_qwk:.4f} | "
            f"Val loss {val_loss:.4f} | M-Net QWK {baseline:.4f} | "
            f"M-Net + A-Net QWK {val_qwk:.4f}",
            flush=True,
        )
        if args.smoke_test:
            print("Smoke test passed.", flush=True)
            return
        if not math.isfinite(val_qwk) or not math.isfinite(baseline):
            raise FloatingPointError("Validation QWK is undefined.")

        args.output.mkdir(parents=True, exist_ok=True)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_qwk=train_qwk,
                val_qwk=val_qwk,
                mnet_val_qwk=baseline,
                lr=optimizer.param_groups[0]["lr"],
            )
        )
        if val_qwk > best_qwk:
            best_qwk, best_epoch, stale = val_qwk, epoch, 0
            save_checkpoint(
                dict(
                    anet=anet.state_dict(),
                    epoch=epoch,
                    val_qwk=val_qwk,
                    mnet_checkpoint=str(args.mnet_checkpoint.resolve()),
                    mnet_epoch=checkpoint.get("epoch"),
                    mnet_val_qwk=baseline,
                    settings=dict(
                        split="eyepacs_kaggle_train_public",
                        train_dir=str(train_dir.resolve()),
                        test_dir=str(test_dir.resolve()),
                        train_labels=str(labels.resolve()),
                        solution=str(solution.resolve()),
                        lr=args.lr,
                        lr_step=args.lr_step,
                        lr_gamma=args.lr_gamma,
                        accumulation_steps=args.accumulation_steps,
                    ),
                ),
                args.output / "best_anet.pt",
            )
            save_maps(
                mnet,
                anet,
                val_data[example_index],
                val_pairs[example_index],
                device,
                args.output / "anet_maps.png",
            )
        else:
            stale += 1

        with (args.output / "history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        anet_curves(history, args.output / "training_curves.png", best_epoch)
        if args.patience and stale >= args.patience:
            print(
                f"Early stopping. Best epoch {best_epoch}, validation QWK {best_qwk:.4f}"
            )
            break


# Run one C-Net epoch using cached crops and frozen M-Net and A-Net outputs.
def cnet_epoch(
    mnet,
    anet,
    cnet,
    loader,
    device,
    loss_fn,
    progress,
    *,
    offset=0,
    optimizer=None,
    scheduler=None,
    accumulation=12,
):
    training = optimizer is not None
    cnet.train(training)
    if training:
        for layer in cnet.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
    phase = "Train" if training else "Validation"
    actual, global_pred, attention_pred, full_pred = [], [], [], []
    total_loss, updates = 0.0, 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    progress.show(offset, phase)

    for step, (images, labels, patches, valid) in enumerate(loader, 1):
        with torch.no_grad():
            maps, paired = mnet.extract_features(images.to(device))
            whole_scores = mnet.classifier(paired).reshape(-1, 5)
            attention_scores, _ = anet(maps.flatten(0, 1))
            baseline = whole_scores + attention_scores

        targets = labels.flatten().to(device)
        with torch.set_grad_enabled(training):
            crop_scores = cnet(
                patches[0].to(device), valid[0].to(device), paired.flatten(0, 1)
            )
            full = baseline + crop_scores
            loss = loss_fn(full, targets).mean()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"{phase} batch {step}: non-finite loss")
            if training and loss.requires_grad:
                group_start = ((step - 1) // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                (loss / group_size).backward()

        if training and (step % accumulation == 0 or step == len(loader)):
            if cnet.classifier.weight.grad is not None:
                nn.utils.clip_grad_norm_(
                    cnet.parameters(), math.inf, error_if_nonfinite=True
                )
                optimizer.step()
                scheduler.step()
                updates += 1
            optimizer.zero_grad(set_to_none=True)

        total_loss += value * targets.numel()
        actual.extend(labels.flatten().tolist())
        global_pred.extend(whole_scores.argmax(1).tolist())
        attention_pred.extend(baseline.argmax(1).tolist())
        full_pred.extend(full.detach().argmax(1).tolist())
        if step == 1 or step % progress.log_every == 0 or step == len(loader):
            progress.show(offset + step, phase)

    print(f"\n{phase} grades 0–4: {[full_pred.count(g) for g in GRADES]}", flush=True)
    return (
        total_loss / len(actual),
        qwk(actual, full_pred),
        qwk(actual, global_pred),
        qwk(actual, attention_pred),
        updates,
    )


# Plot loss and QWK against the M-Net + A-Net baseline for C-Net or joint training.
def cnet_curves(history, path, best_epoch):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, suffix, label in zip(axes, ("loss", "qwk"), ("Weighted loss", "QWK")):
        for split, title in (("train", "Training"), ("val", "Validation")):
            axis.plot(
                epochs,
                [row[f"{split}_{suffix}"] for row in history],
                marker="o",
                label=title,
            )
        axis.axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.2)
    axes[1].axhline(
        history[0]["mnet_anet_qwk"],
        color="black",
        linestyle=":",
        label="M-Net + A-Net baseline",
    )
    for axis in axes:
        axis.legend()
    fig.savefig(path, dpi=220)
    plt.close(fig)


# Train C-Net on cached crops and save the checkpoint with the best validation QWK.
def train_cnet(argv):
    parser = argparse.ArgumentParser(description="Train cnet")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--train-dir", type=Path, default=Path(r"train_492"))
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path(r"val_492"),
        help="Prepared Kaggle public images. Override for another directory.",
    )
    parser.add_argument("--train-labels", type=Path)
    parser.add_argument("--solution", type=Path)

    parser.add_argument(
        "--crop-cache", type=Path, default=Path("outputs/cnet_kaggle_cache")
    )
    parser.add_argument(
        "--mnet-checkpoint",
        type=Path,
        default=Path("outputs/mnet_10k_gamma03/best_mnet.pt"),
    )
    parser.add_argument(
        "--anet-checkpoint",
        type=Path,
        default=Path("outputs/anet_from_mnet_10k_gamma03/best_anet.pt"),
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/cnet_kaggle"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--accumulation-steps", type=int, default=12)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=3e-5)
    parser.add_argument("--lr-step", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.accumulation_steps, args.lr_step) < 1:
        parser.error("Epochs, accumulation, and LR step must be positive.")
    if args.patience < 0 or args.workers < 0:
        parser.error("Patience and workers must be nonnegative.")
    if not all(math.isfinite(lr) and lr > 0 for lr in (args.backbone_lr, args.head_lr)):
        parser.error("Both learning rates must be finite and positive.")

    root = args.root
    cache = root / args.crop_cache
    output = root / (
        args.output
        or (
            "outputs/joint_kaggle_fresh_direct_w4"
            if args.anet_scale == 1
            else "outputs/joint_kaggle_weighted_a010"
            if args.anet_scale == 0.1
            else f"outputs/joint_alpha_{args.anet_scale:g}"
        )
    )
    if not args.smoke_test and output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory.")
    m_path, a_path = root / args.mnet_checkpoint, root / args.anet_checkpoint
    labels = args.train_labels or root / "trainLabels.csv"
    if labels.is_dir():
        labels /= "trainLabels.csv"
    solution = args.solution or root / "retinopathy_solution.csv"
    train_pairs, val_pairs = load_official_splits(
        args.train_dir, args.test_dir, labels, solution
    )
    settings = json.loads((cache / "settings.json").read_text(encoding="utf-8"))
    if settings.get("split") != "eyepacs_kaggle_train_public":
        parser.error(
            "Generate a new cache with crops.py for the official Kaggle split."
        )
    for key, path in (
        ("mnet_sha256", m_path),
        ("anet_sha256", a_path),
        ("labels_sha256", labels),
        ("solution_sha256", solution),
    ):
        if settings[key] != sha256(path):
            parser.error(
                f"The file differs from the one used to build the cache: {path}"
            )

    counts = Counter(grade for pair in train_pairs for _, grade in pair)
    if any(counts[g] == 0 for g in GRADES):
        raise ValueError(f"Missing training grades: {counts}")
    manifest = "manifest.jsonl"
    if args.smoke_test and (cache / "trial_manifest.jsonl").is_file():
        manifest = "trial_manifest.jsonl"
    records, (train_pairs, val_pairs) = read_cache(
        cache, manifest, (("train", train_pairs), ("val", val_pairs)), args.smoke_test
    )

    if args.smoke_test:
        available = [
            pair
            for pair in train_pairs
            if any(records[path.stem]["crops"] for path, _ in pair)
        ]
        if not available:
            parser.error("Smoke test needs a training pair with at least one patch.")
        train_pairs = [
            max(
                available,
                key=lambda pair: sum(
                    len(records[path.stem]["crops"]) for path, _ in pair
                ),
            )
        ]
        val_pairs = val_pairs[:8]

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mnet = MNet(pretrained=False)
    mnet.load_state_dict(
        torch.load(m_path, map_location="cpu", weights_only=True)["model"]
    )
    mnet.to(device).requires_grad_(False).eval()
    anet = ANet()
    anet.load_state_dict(
        torch.load(a_path, map_location="cpu", weights_only=True)["anet"]
    )
    anet.to(device).requires_grad_(False).eval()
    cnet = CNet(mnet.classifier.in_features).to(device)
    optimizer = torch.optim.SGD(
        [
            {"params": cnet.backbone.parameters(), "lr": args.backbone_lr},
            {"params": cnet.classifier.parameters(), "lr": args.head_lr},
        ],
        momentum=0.9,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step, gamma=0.1)
    frequencies = torch.tensor(
        [counts[g] for g in GRADES], device=device, dtype=torch.float32
    )
    weights = frequencies.rsqrt()
    weights /= (weights * frequencies).sum() / frequencies.sum()
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="none")

    options = dict(
        batch_size=1, num_workers=args.workers, persistent_workers=args.workers > 0
    )
    train_loader = DataLoader(
        CropPairs(train_pairs, records, cache, augment=True), shuffle=True, **options
    )
    val_loader = DataLoader(
        CropPairs(val_pairs, records, cache, augment=False), **options
    )
    epochs = 1 if args.smoke_test else args.epochs
    history = []
    best, stale, best_epoch = -math.inf, 0, None
    print(
        f"{device} | {len(train_pairs):,} train / {len(val_pairs):,} val pairs | "
        f"Retina mask: {settings['retina_mask']}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        progress = EpochProgress(epoch, epochs, len(train_loader) + len(val_loader), 10)
        train_loss, train_qwk, _, _, updates = cnet_epoch(
            mnet,
            anet,
            cnet,
            train_loader,
            device,
            loss_fn,
            progress,
            optimizer=optimizer,
            scheduler=scheduler,
            accumulation=args.accumulation_steps,
        )
        val_loss, val_qwk, mnet_qwk, mnet_anet_qwk, _ = cnet_epoch(
            mnet,
            anet,
            cnet,
            val_loader,
            device,
            loss_fn,
            progress,
            offset=len(train_loader),
        )
        print(
            f"Epoch {epoch} | updates {updates:,} | loss {train_loss:.4f}/{val_loss:.4f} | "
            f"validation QWK M-Net {mnet_qwk:.6f} | M+A {mnet_anet_qwk:.6f} | "
            f"M+A+C {val_qwk:.6f}",
            flush=True,
        )

        if args.smoke_test:
            if updates != 1:
                raise RuntimeError("Smoke test did not complete one optimizer update.")
            print(
                "Smoke test passed: one C-Net update and finite train/validation losses."
            )
            return
        if not math.isfinite(val_qwk):
            raise FloatingPointError("Full validation QWK is undefined.")

        output.mkdir(parents=True, exist_ok=True)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_qwk=train_qwk,
                val_qwk=val_qwk,
                mnet_qwk=mnet_qwk,
                mnet_anet_qwk=mnet_anet_qwk,
                updates=updates,
                backbone_lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[1]["lr"],
            )
        )
        if val_qwk > best:
            best, best_epoch, stale = val_qwk, epoch, 0
            save_checkpoint(
                dict(
                    cnet=cnet.state_dict(),
                    epoch=epoch,
                    val_qwk=best,
                    cache_settings=settings,
                ),
                output / "best_cnet.pt",
            )
        else:
            stale += 1
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        cnet_curves(history, output / "training_curves.png", best_epoch)
        if args.patience and stale >= args.patience:
            break
    print(f"Best epoch: {best_epoch} | validation QWK: {best:.6f}", flush=True)


# Set all network modes while keeping backbone BatchNorm statistics fixed during training.
def set_modes(mnet, anet, cnet, training):
    for net in (mnet, anet, cnet):
        net.train(training)
    if training:
        for backbone in (mnet.backbone, cnet.backbone):
            for layer in backbone.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()


# Run one joint epoch and compare M-Net, M-Net + scaled A-Net and full-model QWK.
def joint_epoch(
    mnet,
    anet,
    cnet,
    loader,
    device,
    loss_fn,
    progress,
    *,
    offset=0,
    optimizer=None,
    scheduler=None,
    accumulation=12,
    anet_scale=1.0,
):
    training = optimizer is not None
    set_modes(mnet, anet, cnet, training)
    phase = "Train" if training else "Validation"
    actual, whole_pred, ma_pred, full_pred = [], [], [], []
    total_loss, updates = 0.0, 0
    params = (
        [p for group in optimizer.param_groups for p in group["params"]]
        if training
        else []
    )
    if training:
        optimizer.zero_grad(set_to_none=True)
    progress.show(offset, phase)

    for step, (images, labels, patches, valid) in enumerate(loader, 1):
        targets = labels.flatten().to(device)
        with torch.set_grad_enabled(training):
            maps, paired = mnet.extract_features(images.to(device))
            whole = mnet.classifier(paired).reshape(-1, 5)
            attention, _ = anet(maps.flatten(0, 1))
            crops = cnet(
                patches[0].to(device), valid[0].to(device), paired.flatten(0, 1)
            )
            fused = whole + anet_scale * attention
            full = fused + crops
            loss = loss_fn(full, targets).mean()
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"{phase} batch {step}: non-finite loss")
            if training:
                group_start = ((step - 1) // accumulation) * accumulation
                group_size = min(accumulation, len(loader) - group_start)
                (loss / group_size).backward()

        if training and (step % accumulation == 0 or step == len(loader)):
            nn.utils.clip_grad_norm_(params, math.inf, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1

        total_loss += value * targets.numel()
        actual.extend(labels.flatten().tolist())
        whole_pred.extend(whole.detach().argmax(1).tolist())
        ma_pred.extend(fused.detach().argmax(1).tolist())
        full_pred.extend(full.detach().argmax(1).tolist())
        if step == 1 or step % progress.log_every == 0 or step == len(loader):
            progress.show(offset + step, phase)

    print(f"\n{phase} grades 0–4: {[full_pred.count(g) for g in GRADES]}", flush=True)
    return (
        total_loss / len(actual),
        qwk(actual, full_pred),
        qwk(actual, whole_pred),
        qwk(actual, ma_pred),
        updates,
    )


# Fine-tune all three networks with cached crops and a configurable A-Net weight.
def train_joint(argv):
    parser = argparse.ArgumentParser(description="Train joint")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--train-dir", type=Path, default=Path(r"train_492"))
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path(r"val_492"),
        help="Prepared Kaggle public images. Override for another directory.",
    )
    parser.add_argument("--train-labels", type=Path)
    parser.add_argument("--solution", type=Path)

    parser.add_argument(
        "--crop-cache", type=Path, default=Path("outputs/cnet_kaggle_cache")
    )
    parser.add_argument(
        "--mnet-checkpoint",
        type=Path,
        default=Path("outputs/mnet_10k_gamma03/best_mnet.pt"),
    )
    parser.add_argument(
        "--anet-checkpoint",
        type=Path,
        default=Path("outputs/anet_from_mnet_10k_gamma03/best_anet.pt"),
    )
    parser.add_argument("--anet-scale", "--alpha", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last_joint.pt in the output directory.",
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Total target epoch count."
    )
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--accumulation-steps", type=int, default=12)
    parser.add_argument("--backbone-lr", type=float, default=1e-6)
    parser.add_argument("--head-lr", type=float, default=3e-6)
    parser.add_argument("--cnet-backbone-lr", type=float, default=1e-5)
    parser.add_argument("--cnet-head-lr", type=float, default=3e-5)
    parser.add_argument("--lr-step", type=int, default=20_000)
    parser.add_argument(
        "--baseline-qwk",
        type=float,
        default=0.774313,
        help="Frozen M-Net + A-Net validation QWK, drawn as a line on the plot.",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Checkpoint M-Net activations if the GPU runs out of memory.",
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--validate-before-training",
        action="store_true",
        help="Evaluate the initial weights before epoch 1.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.anet_scale) or args.anet_scale <= 0:
        parser.error("--anet-scale must be finite and positive.")
    if min(args.epochs, args.accumulation_steps, args.lr_step) < 1:
        parser.error("Epochs, accumulation, and LR step must be positive.")
    if args.patience < 0 or args.workers < 0:
        parser.error("Patience and workers must be nonnegative.")
    if not all(
        math.isfinite(lr) and lr > 0
        for lr in (
            args.backbone_lr,
            args.head_lr,
            args.cnet_backbone_lr,
            args.cnet_head_lr,
        )
    ):
        parser.error("Both learning rates must be finite and positive.")

    root = args.root
    cache = root / args.crop_cache
    output = root / (
        args.output
        or (
            "outputs/joint_kaggle_fresh_direct_w4"
            if args.anet_scale == 1
            else "outputs/joint_kaggle_weighted_a010"
            if args.anet_scale == 0.1
            else f"outputs/joint_alpha_{args.anet_scale:g}"
        )
    )
    last_path = output / "last_joint.pt"
    if args.resume:
        if args.smoke_test:
            parser.error("--resume cannot be combined with --smoke-test.")
        if not last_path.is_file():
            parser.error(f"No resumable checkpoint at {last_path}.")
    elif not args.smoke_test and output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory.")
    m_path, a_path = root / args.mnet_checkpoint, root / args.anet_checkpoint
    labels = args.train_labels or root / "trainLabels.csv"
    if labels.is_dir():
        labels /= "trainLabels.csv"
    solution = args.solution or root / "retinopathy_solution.csv"
    train_pairs, val_pairs = load_official_splits(
        args.train_dir, args.test_dir, labels, solution
    )
    settings = json.loads((cache / "settings.json").read_text(encoding="utf-8"))
    if settings.get("split") != "eyepacs_kaggle_train_public":
        parser.error(
            "Generate a new cache with crops.py for the official Kaggle split."
        )
    for key, path in (
        ("mnet_sha256", m_path),
        ("anet_sha256", a_path),
        ("labels_sha256", labels),
        ("solution_sha256", solution),
    ):
        if settings[key] != sha256(path):
            parser.error(
                f"The file differs from the one used to build the cache: {path}"
            )

    counts = Counter(grade for pair in train_pairs for _, grade in pair)
    if any(counts[g] == 0 for g in GRADES):
        raise ValueError(f"Missing training grades: {counts}")
    manifest = "manifest.jsonl"
    if args.smoke_test and (cache / "trial_manifest.jsonl").is_file():
        manifest = "trial_manifest.jsonl"
    records, (train_pairs, val_pairs) = read_cache(
        cache, manifest, (("train", train_pairs), ("val", val_pairs)), args.smoke_test
    )
    if args.smoke_test:
        available = [
            pair
            for pair in train_pairs
            if any(records[path.stem]["crops"] for path, _ in pair)
        ]
        if not available:
            parser.error("Smoke test needs a training pair with at least one patch.")
        train_pairs = [
            max(
                available,
                key=lambda pair: sum(
                    len(records[path.stem]["crops"]) for path, _ in pair
                ),
            )
        ]
        val_pairs = val_pairs[:8]

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mnet = MNet(pretrained=False)
    mnet.load_state_dict(
        torch.load(m_path, map_location="cpu", weights_only=True)["model"]
    )
    mnet.to(device)
    anet = ANet()
    anet.load_state_dict(
        torch.load(a_path, map_location="cpu", weights_only=True)["anet"]
    )
    anet.to(device)
    cnet = CNet(mnet.classifier.in_features)
    cnet.to(device)
    if args.grad_checkpoint:
        if not hasattr(mnet.backbone, "set_grad_checkpointing"):
            parser.error("This timm backbone has no set_grad_checkpointing.")
        mnet.backbone.set_grad_checkpointing(True)

    optimizer = torch.optim.SGD(
        [
            {"params": mnet.backbone.parameters(), "lr": args.backbone_lr},
            {
                "params": list(mnet.projection.parameters())
                + list(mnet.classifier.parameters()),
                "lr": args.head_lr,
            },
            {"params": anet.parameters(), "lr": args.head_lr},
            {"params": cnet.backbone.parameters(), "lr": args.cnet_backbone_lr},
            {"params": cnet.classifier.parameters(), "lr": args.cnet_head_lr},
        ],
        momentum=0.9,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_step, gamma=0.1)
    frequencies = torch.tensor(
        [counts[g] for g in GRADES], device=device, dtype=torch.float32
    )
    weights = frequencies.rsqrt()
    weights /= (weights * frequencies).sum() / frequencies.sum()
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="none")

    options = dict(
        batch_size=1,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(
        CropPairs(train_pairs, records, cache, augment=True), shuffle=True, **options
    )
    val_loader = DataLoader(
        CropPairs(val_pairs, records, cache, augment=False), **options
    )
    epochs = 1 if args.smoke_test else args.epochs
    history, best, stale, best_epoch = [], -math.inf, 0, None
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["cache_settings"] != settings:
            parser.error("The crop cache settings differ from the saved run.")
        if checkpoint.get("anet_scale", 1.0) != args.anet_scale:
            parser.error("--anet-scale must match the resumed run.")
        if checkpoint["accumulation_steps"] != args.accumulation_steps:
            parser.error("Use the same --accumulation-steps as the saved run.")
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > epochs:
            parser.error(f"--epochs must exceed the saved epoch ({start_epoch - 1}).")
        mnet.load_state_dict(checkpoint["mnet"])
        anet.load_state_dict(checkpoint["anet"])
        cnet.load_state_dict(checkpoint["cnet"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        best, stale, best_epoch = (
            checkpoint["best"],
            checkpoint["stale"],
            checkpoint["best_epoch"],
        )
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        print(f"Resuming at epoch {start_epoch} of {epochs}.", flush=True)

    print(
        f"{device} | {len(train_pairs):,} train / {len(val_pairs):,} val pairs | "
        f"Retina mask: {settings['retina_mask']} | joint fine-tuning",
        flush=True,
    )

    if args.validate_before_training and not args.resume and not args.smoke_test:
        print(
            "Evaluating the starting checkpoints on the full validation split.",
            flush=True,
        )
        progress = EpochProgress(1, 1, len(val_loader), 100)
        _, pre_full, pre_mnet, pre_ma, _ = joint_epoch(
            mnet,
            anet,
            cnet,
            val_loader,
            device,
            loss_fn,
            progress,
            anet_scale=args.anet_scale,
        )
        print(
            f"\nBefore training | M-Net {pre_mnet:.6f} | M+scaled A {pre_ma:.6f} | "
            f"M+scaled A+C {pre_full:.6f}",
            flush=True,
        )

    for epoch in range(start_epoch, epochs + 1):
        progress = EpochProgress(epoch, epochs, len(train_loader) + len(val_loader), 10)
        train_loss, train_qwk, _, _, updates = joint_epoch(
            mnet,
            anet,
            cnet,
            train_loader,
            device,
            loss_fn,
            progress,
            optimizer=optimizer,
            scheduler=scheduler,
            accumulation=args.accumulation_steps,
            anet_scale=args.anet_scale,
        )
        val_loss, val_qwk, whole_qwk, ma_qwk, _ = joint_epoch(
            mnet,
            anet,
            cnet,
            val_loader,
            device,
            loss_fn,
            progress,
            offset=len(train_loader),
            anet_scale=args.anet_scale,
        )
        print(
            f"Epoch {epoch} | updates {updates:,} | loss {train_loss:.4f}/{val_loss:.4f} | "
            f"validation QWK M-Net {whole_qwk:.6f} | M+scaled A {ma_qwk:.6f} | "
            f"M+scaled A+C {val_qwk:.6f} | frozen M+A baseline {args.baseline_qwk:.6f}",
            flush=True,
        )

        if args.smoke_test:
            if updates != 1:
                raise RuntimeError("Smoke test did not complete one optimizer update.")
            if device.type == "cuda":
                print(
                    f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                    flush=True,
                )
            print("Smoke test passed.")
            return
        if not math.isfinite(val_qwk):
            raise FloatingPointError("Full validation QWK is undefined.")

        output.mkdir(parents=True, exist_ok=True)
        history.append(
            dict(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_qwk=train_qwk,
                val_qwk=val_qwk,
                mnet_qwk=whole_qwk,
                ma_qwk=ma_qwk,
                mnet_anet_qwk=args.baseline_qwk,
                updates=updates,
                backbone_lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[1]["lr"],
                cnet_backbone_lr=optimizer.param_groups[3]["lr"],
                cnet_head_lr=optimizer.param_groups[4]["lr"],
                cnet_delta_qwk=val_qwk - ma_qwk,
            )
        )
        if val_qwk > best:
            best, best_epoch, stale = val_qwk, epoch, 0
            save_checkpoint(
                dict(
                    mnet=mnet.state_dict(),
                    anet=anet.state_dict(),
                    cnet=cnet.state_dict(),
                    epoch=epoch,
                    val_qwk=best,
                    cache_settings=settings,
                    anet_scale=args.anet_scale,
                ),
                output / "best_joint.pt",
            )
        else:
            stale += 1
        last_checkpoint = dict(
            mnet=mnet.state_dict(),
            anet=anet.state_dict(),
            cnet=cnet.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=epoch,
            val_qwk=val_qwk,
            cache_settings=settings,
            history=history,
            best=best,
            stale=stale,
            best_epoch=best_epoch,
            accumulation_steps=args.accumulation_steps,
            anet_scale=args.anet_scale,
            python_rng=random.getstate(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device)
            if device.type == "cuda"
            else None,
        )
        temporary_path = last_path.with_suffix(".tmp")
        torch.save(last_checkpoint, temporary_path)
        temporary_path.replace(last_path)

        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        cnet_curves(history, output / "training_curves.png", best_epoch)
        if args.patience and stale >= args.patience:
            break
    print(f"Best epoch: {best_epoch} | validation QWK: {best:.6f}", flush=True)


# Select the requested training stage and pass it the remaining command-line arguments.
def main():
    stages = {
        "mnet": train_mnet,
        "anet": train_anet,
        "cnet": train_cnet,
        "joint": train_joint,
    }
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False
    )
    parser.add_argument("--stage", choices=stages, required=True)
    if sys.argv[1:] in ([], ["--help"], ["-h"]):
        parser.print_help()
        print("Use --stage NAME --help for stage-specific options.")
        return
    args, rest = parser.parse_known_args()
    stages[args.stage](rest)


if __name__ == "__main__":
    main()
