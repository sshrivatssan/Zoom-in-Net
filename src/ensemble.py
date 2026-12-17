"""Train and evaluate a three-seed Zoom-in-Net ensemble on EyePACS.

Run from the repository root with the seed-42 checkpoints and crop cache in place.
If this file is in src/, use python src/ensemble.py in the commands below.

    python ensemble.py check     # Validate inputs and run a forward pass.
    python ensemble.py run       # Train or resume seeds 123 and 2026, then score Public.
    python ensemble.py public    # Evaluate all three members on the Public split.
    python ensemble.py private   # Evaluate all three members on the Private split.

Training defaults to 10 M-Net epochs, 10 A-Net epochs and 3 joint epochs.
The best validation checkpoint feeds the next stage. Each seed uses its own
fixed crops during joint training. Evaluation averages the three probability
vectors obtained from softmax(M + 0.1*A + C).

Use --help for path and schedule overrides. When resuming, pass the same
--outputs and --crop-root as before. Use --private42 for an existing private
seed-42 cache. Fresh training requires access to timm pretrained weights.
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

# Data, network definitions and epoch routines from the original training scripts.
EXPECTED_EYES = {"Train": 35_126, "Public": 10_906, "Private": 42_670}


# Read EyePACS grades and optional competition split labels by image ID.
def read_labels(path, competition=False):
    if path.is_dir():
        path = path / path.name

    partitions = {"Public": {}, "Private": {}} if competition else {"Train": {}}
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"image", "level", "Usage"} if competition else {"image", "level"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            image_id = row["image"].strip()
            patient, _, eye = image_id.rpartition("_")
            grade = int(row["level"])
            split = row["Usage"].strip() if competition else "Train"
            if not patient or eye not in {"left", "right"} or not 0 <= grade <= 4:
                raise ValueError(f"Invalid eye ID or grade: {image_id}")
            if image_id in seen or split not in partitions:
                raise ValueError(
                    f"Duplicate image ID or unknown partition: {image_id}, {split}"
                )
            seen.add(image_id)
            partitions[split].setdefault(patient, {})[eye] = (image_id, grade)
    return partitions


# Index image files by their filename stems.
def index_images(image_dir):
    paths = {}
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in paths:
                raise ValueError(f"Multiple images for {path.stem} in {image_dir}")
            paths[path.stem] = path

    return paths


# Match each patient's left and right images with their grades.
def build_pairs(partition, image_dir):
    paths = index_images(image_dir)
    pairs = []
    for eyes in partition.values():
        pair = []
        for eye in ("left", "right"):
            image_id, grade = eyes[eye]
            if image_id not in paths:
                raise FileNotFoundError(f"Missing image for {image_id} in {image_dir}")
            pair.append((paths[image_id], grade))
        pairs.append(tuple(pair))
    return pairs


# Build paired datasets for the requested official EyePACS splits.
def load_official_splits(
    train_dir, test_dir, train_csv, solution_csv, *, include_private=False
):
    """Return Kaggle Train/Public pairs and optionally Private pairs."""
    partitions = read_labels(Path(train_csv))
    partitions.update(read_labels(Path(solution_csv), competition=True))

    assigned = set()
    for split, patients in partitions.items():
        count = sum(len(eyes) for eyes in patients.values())
        if count != EXPECTED_EYES[split]:
            raise ValueError(
                f"{split}: expected {EXPECTED_EYES[split]:,} eyes, found {count:,}"
            )
        for patient, eyes in patients.items():
            if patient in assigned or set(eyes) != {"left", "right"}:
                raise ValueError(
                    f"Patient {patient} overlaps partitions or has an incomplete pair in {split}"
                )
            assigned.add(patient)

    train = build_pairs(partitions["Train"], Path(train_dir))
    public = build_pairs(partitions["Public"], Path(test_dir))
    if include_private:
        return train, public, build_pairs(partitions["Private"], Path(test_dir))
    return train, public


# Trim dark margins around the retinal field.
def crop_black_border(image):
    # Find the retinal field in grayscale and crop the original RGB image.
    gray = np.asarray(image.convert("L"))
    from scipy import ndimage
    regions, count = ndimage.label(gray > 8, structure=np.ones((3, 3)))
    if count == 0:
        return image

    areas = np.bincount(regions.ravel())
    largest = int(np.argmax(areas[1:])) + 1
    if areas[largest] < 0.05 * gray.size:
        return image

    rows, cols = ndimage.find_objects(regions)[largest - 1]
    width = cols.stop - cols.start
    height = rows.stop - rows.start
    margin = round(0.02 * max(width, height))

    left = max(0, cols.start - margin)
    top = max(0, rows.start - margin)
    right = min(image.width, cols.stop + margin)
    bottom = min(image.height, rows.stop + margin)
    return image.crop((left, top, right, bottom))


class EyePACSPairs(Dataset):
    # Store eye pairs and preprocessing and augmentation settings.
    def __init__(self, pairs, training=False, preprocessed=False):
        self.preprocessed = preprocessed
        self.pairs = pairs
        self.training = training

    # Return the number of patient pairs.
    def __len__(self):
        return len(self.pairs)

    # Load both eyes and their grades, applying the requested transforms.
    def __getitem__(self, index):
        images = []
        grades = []

        for path, grade in self.pairs[index]:
            with Image.open(path) as file:
                image = file.convert("RGB")
            if self.preprocessed:
                if image.size != (492, 492):
                    raise ValueError(f"Expected a preprocessed 492 x 492 image: {path}")
            else:
                image = crop_black_border(image)

            if self.training:
                angle = random.choice((0, 90, 180, 270))
                image = image.rotate(angle, expand=True)
                if random.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if not self.preprocessed:
                image = image.resize((492, 492), Image.Resampling.BILINEAR)
            pixels = np.array(image)
            tensor = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255.0

            images.append(tensor)
            grades.append(grade)

        # Left eye first, right eye second.
        return torch.stack(images), torch.tensor(grades, dtype=torch.long)


class MNet(nn.Module):
    # Build the M-Net backbone, channel projection and paired-eye classifier.
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            "inception_resnet_v2.tf_in1k", pretrained=pretrained, num_classes=0
        )

        # The stock backbone has 1536 channels. Match the paper's 1024-channel tap.
        self.projection = nn.Conv2d(self.backbone.num_features, 1024, kernel_size=1)
        self.classifier = nn.Linear(2048, 5)

        config = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(config["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config["std"]).view(1, 3, 1, 1))

    # Extract spatial maps and concatenate each eye's features with its fellow eye.
    def extract_features(self, images):
        """Return spatial maps and paired whole-image features for each eye."""
        if images.ndim != 5 or images.shape[1:] != (2, 3, 492, 492):
            raise ValueError("Expected image shape (batch, 2, 3, 492, 492).")

        batch = images.shape[0]
        eyes = images.flatten(0, 1)
        eyes = (eyes - self.mean) / self.std

        maps = self.projection(self.backbone.forward_features(eyes))
        if maps.shape[-2:] != (14, 14):
            raise RuntimeError(
                f"Expected a 14 × 14 feature grid, got {maps.shape[-2:]}."
            )

        # Average the spatial positions separately in every channel.
        pooled = maps.mean(dim=(-2, -1)).reshape(batch, 2, 1024)
        # Each prediction sees its own eye first and the fellow eye second.
        paired = torch.cat((pooled, pooled.flip(dims=(1,))), dim=-1)
        return maps.reshape(batch, 2, 1024, 14, 14), paired

    # Predict five grade logits for each eye in a pair.
    def forward(self, images):
        _, paired = self.extract_features(images)
        return self.classifier(paired)


# Import the kappa metric only when scoring predictions.
def cohen_kappa_score(*args, **kwargs):
    from sklearn.metrics import cohen_kappa_score as score
    return score(*args, **kwargs)


# Measure how long the loader takes to deliver each batch.
def timed_batches(loader, phase):
    # Measure the consumer's visible stall rather than background prefetch work.
    start = perf_counter()
    batches = iter(loader)
    window = wait = 0.0
    count = 0
    for i in range(1, len(loader) + 1):
        before = perf_counter()
        data = next(batches)
        ready = perf_counter()
        if i == 1:
            print(f"\n{phase} first batch ready in {ready-start:.2f} s", flush=True)
        else:
            if not count:
                window = before
            wait += ready - before
            count += 1
        yield i, data
        if count and (i == 201 or i % 2000 == 0 or i == len(loader)):
            span = max(perf_counter() - window, 1e-9)
            print(f"\n{phase} speed | {count/span:.2f} batches/s | "
                  f"batch {1000*span/count:.1f} ms | "
                  f"loader wait {1000*wait/count:.1f} ms ({100*wait/span:.1f}%)",
                  flush=True)
            count = 0
            wait = 0.0


class EpochProgress:
    """Show one terminal line for all training and validation batches."""

    # Initialize the epoch timer and reporting interval.
    def __init__(self, epoch, epochs, total, log_every):
        self.epoch = epoch
        self.epochs = epochs
        self.total = total
        self.log_every = log_every
        self.started = perf_counter()
        self.width = 0

    # Display batch progress and estimated time remaining.
    def show(self, completed, phase):
        fraction = completed / self.total
        filled = int(fraction * 24)
        bar = "#" * filled + "-" * (24 - filled)
        elapsed = perf_counter() - self.started
        eta = (
            f"{elapsed / completed * (self.total - completed) / 60:5.1f} min"
            if completed
            else "      --"
        )
        # Reserve 100% for the last validation batch.
        percent = 100.0 if completed == self.total else min(99.9, 100 * fraction)
        line = (
            f"Epoch {self.epoch}/{self.epochs} [{bar}] {percent:5.1f}% | "
            f"{phase:10} | {completed:,}/{self.total:,} batches | ETA {eta}"
        )
        self.width = max(self.width, len(line))
        print("\r" + line.ljust(self.width), end="", flush=True)


# Train or validate M-Net for one epoch and collect grading metrics.
def m_epoch(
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
        # Reuse pretrained running statistics while keeping affine parameters trainable.
        for module in model.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
    phase = "Train" if training else "Validation"
    total_batches = len(loader)
    progress.show(offset, phase)
    total_loss = 0.0
    targets, predictions = [], []

    with torch.set_grad_enabled(training):
        for batch, (images, grades) in timed_batches(loader, phase):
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
                # Weight by eye count so the last, smaller group is averaged correctly.
                (loss * (grades.numel() / group_eyes)).backward()
                if batch % accumulation == 0 or batch == total_batches:
                    # Check gradients before the optimizer can change the weights.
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


# Plot training and validation loss and QWK across epochs.
def save_curves(history, path, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric, label in zip(
        axes,
        ("loss", "qwk"),
        ("Class-weighted cross-entropy", "Quadratic weighted kappa"),
    ):
        axis.plot(
            epochs,
            [row[f"train_{metric}"] for row in history],
            marker="o",
            label="Training",
        )
        axis.plot(
            epochs,
            [row[f"val_{metric}"] for row in history],
            marker="s",
            label="Validation",
        )
        if best_epoch is not None:
            axis.axvline(
                best_epoch, color="gray", linestyle="--", label="Best validation QWK"
            )
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend()
    figure.savefig(path, dpi=220)
    plt.close(figure)


# Write a checkpoint to a temporary file before replacing the destination.
def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


class ANet(nn.Module):
    # Build parallel branches for grade scores and spatial attention.
    def __init__(self):
        super().__init__()
        self.score = nn.Conv2d(1024, 5, 1)
        self.attention = nn.Sequential(
            nn.Conv2d(1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Conv2d(1024, 5, 1),
        )

    # Weight each grade's score map by its spatial attention and sum the result.
    def forward(self, features):
        scores = self.score(features)
        raw = self.attention(features)
        attention = raw.flatten(2).softmax(dim=-1).reshape_as(raw)
        gated = scores * attention
        return gated.sum(dim=(-2, -1)), (scores, attention, gated)


# Extract M-Net feature maps and logits without tracking gradients.
def frozen_features(mnet, images):
    with torch.no_grad():
        maps, paired_features = mnet.extract_features(images)
        logits = mnet.classifier(paired_features).reshape(-1, 5)
    return maps.flatten(0, 1), logits


# Train or validate A-Net using frozen M-Net outputs.
def a_epoch(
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
        for step, (images, grades) in timed_batches(loader, phase):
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


WHOLE = 492
HIGH = 1230
PATCH = 384
SUPPRESS = 200
MAX_CROPS = 4


# Map grid coordinates to crop starts within the high-resolution image.
def patch_starts():
    centers = ((np.arange(WHOLE) + 0.5) * HIGH / WHOLE).astype(np.int32)
    return np.clip(centers - PATCH // 2, 0, HIGH - PATCH)


# Count bright pixels in each candidate crop using an integral image.
def eligible_locations(image, minimum_fraction):
    """Use a brightness-based field mask to filter candidate patch centers."""
    retina = np.asarray(image.convert("L")) > 8
    integral = np.pad(retina, ((1, 0), (1, 0))).cumsum(0, dtype=np.int32)
    integral = integral.cumsum(1, dtype=np.int32)
    starts = patch_starts()
    ends = starts + PATCH
    counts = (
        integral[np.ix_(ends, ends)]
        - integral[np.ix_(starts, ends)]
        - integral[np.ix_(ends, starts)]
        + integral[np.ix_(starts, starts)]
    )
    centers = ((np.arange(WHOLE) + 0.5) * HIGH / WHOLE).astype(np.int32)
    return retina[np.ix_(centers, centers)] & (counts >= minimum_fraction * PATCH**2)


# Select positive grade peaks and suppress nearby candidates across grades.
def select_peaks(gated_maps, eligible=None):
    """Select positive peaks across grades 1–4, suppressing nearby locations."""
    if tuple(gated_maps.shape) != (5, 14, 14):
        raise ValueError(f"Expected gated maps (5, 14, 14), got {gated_maps.shape}")
    if not torch.isfinite(gated_maps).all().item():
        raise FloatingPointError("Non-finite A-Net gated maps.")
    response = F.interpolate(
        gated_maps[None, 1:].float(),
        size=(WHOLE, WHOLE),
        mode="bilinear",
        align_corners=False,
    )[0]
    if eligible is not None:
        response.masked_fill_(
            ~torch.from_numpy(eligible).to(response.device), -torch.inf
        )

    starts = patch_starts()
    peaks = []
    half = SUPPRESS // 2
    for _ in range(MAX_CROPS):
        index = int(response.argmax())
        channel, cell = divmod(index, WHOLE * WHOLE)
        row, col = divmod(cell, WHOLE)
        value = float(response[channel, row, col])
        if value <= 0:
            break
        left, top = int(starts[col]), int(starts[row])
        peaks.append(
            {
                "grade_channel": channel + 1,
                "gated_peak": value,
                "row_492": row,
                "col_492": col,
                "box_1230": [left, top, left + PATCH, top + PATCH],
            }
        )
        response[
            :,
            max(0, row - half) : min(WHOLE, row + half),
            max(0, col - half) : min(WHOLE, col + half),
        ] = -torch.inf
    return peaks


# Record the source path, file size and modification time for cache checks.
def fingerprint(path):
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }


# Compute a file digest in blocks to limit memory usage.
def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Save structured metadata as JSON.
def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


# Check whether an existing crop record can be reused.
def ready_record(path, source, cached, grade, split, output):
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record["source"] != source
        or record["cached"] != cached
        or record["grade"] != grade
        or record["split"] != split
    ):
        return None
    if not all((output / crop["file"]).is_file() for crop in record["crops"]):
        return None
    return record


GRADES = list(range(5))


class CropPairs(EyePACSPairs):
    # Attach crop records and augmentation settings to the paired dataset.
    def __init__(self, pairs, records, cache, augment):
        super().__init__(pairs, training=False, preprocessed=True)
        self.records = records
        self.cache = cache
        self.augment = augment

    # Load full images, labels, cached patches and a valid-patch mask.
    def __getitem__(self, index):
        images, grades = super().__getitem__(index)
        patches = torch.zeros((2, MAX_CROPS, 3, PATCH, PATCH), dtype=torch.uint8)
        valid = torch.zeros((2, MAX_CROPS), dtype=torch.bool)

        for eye, (path, _) in enumerate(self.pairs[index]):
            for slot, crop in enumerate(self.records[path.stem]["crops"]):
                with Image.open(self.cache / crop["file"]) as file:
                    rgb = file.convert("RGB")
                    if rgb.size != (PATCH, PATCH):
                        raise ValueError(f"Wrong patch dimensions: {crop['file']}")
                    pixels = np.asarray(rgb)
                if self.augment:
                    pixels = np.rot90(pixels, random.randrange(4))
                    if random.random() < 0.5:
                        pixels = pixels[:, ::-1]
                patches[eye, slot] = torch.from_numpy(pixels.copy()).permute(2, 0, 1)
                valid[eye, slot] = True
        return images, grades, patches, valid


class CNet(nn.Module):
    # Build the crop backbone and zero-initialize the final classifier.
    def __init__(self, paired_dim, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            "inception_v3", pretrained=pretrained, num_classes=0
        )
        self.classifier = nn.Linear(
            paired_dim + self.backbone.num_features, len(GRADES)
        )
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        config = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(config["mean"]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config["std"]).reshape(1, 3, 1, 1))

    # Pool valid crop features and combine them with paired whole-image features.
    def forward(self, patches, valid, paired):
        # Shapes: (eyes, slots, 3, 384, 384), (eyes, slots), (eyes, paired_dim).
        if not valid.any():
            return paired.new_zeros((paired.shape[0], len(GRADES)))

        pixels = patches[valid].float() / 255.0
        pixels = (pixels - self.mean) / self.std
        # Checkpoint chunks to limit activation memory during training.
        vectors = torch.cat(
            [
                checkpoint(self.backbone, chunk, use_reentrant=False)
                if self.training
                else self.backbone(chunk)
                for chunk in pixels.split(2)
            ]
        )
        slots = vectors.new_full((*valid.shape, vectors.shape[-1]), -torch.inf)
        slots[valid] = vectors
        present = valid.any(dim=1, keepdim=True)
        pooled = slots.amax(dim=1)
        pooled = torch.where(present, pooled, torch.zeros_like(pooled))
        scores = self.classifier(torch.cat((paired, pooled), dim=1))
        return scores * present


# Validate the crop manifest against the expected images and splits.
def read_cache(cache, filename, splits, smoke):
    records = {}
    with (cache / filename).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            eye_id = row["eye_id"]
            if eye_id in records or len(row["crops"]) > MAX_CROPS:
                raise ValueError(f"Invalid or duplicate cache record: {eye_id}")
            records[eye_id] = row

    selected = []
    expected = set()
    for split, pairs in splits:
        selected_pairs = []
        for pair in pairs:
            ids = [path.stem for path, _ in pair]
            expected.update(ids)
            if smoke and not any(eye_id in records for eye_id in ids):
                continue
            for eye_id, (_, grade) in zip(ids, pair):
                row = records.get(eye_id)
                if row is None or row["grade"] != grade or row["split"] != split:
                    raise ValueError(
                        f"Missing or mismatched {split} cache record: {eye_id}"
                    )
                for crop in row["crops"]:
                    if not (cache / crop["file"]).is_file():
                        raise FileNotFoundError(cache / crop["file"])
            selected_pairs.append(pair)
        if not selected_pairs:
            raise ValueError(f"No complete {split} pairs in {filename}.")
        selected.append(selected_pairs)
    if records.keys() - expected:
        raise ValueError("Cache contains eyes outside the current EyePACS split.")
    return records, selected


# Compute quadratic weighted kappa from true and predicted grades.
def qwk(actual, predicted):
    return float(
        cohen_kappa_score(actual, predicted, labels=GRADES, weights="quadratic")
    )


# Switch the three networks between training and evaluation modes.
def set_modes(mnet, anet, cnet, training):
    for net in (mnet, anet, cnet):
        net.train(training)
    if training:
        # Same as the earlier runs: backbone BatchNorm stays in eval mode (tiny batches).
        for backbone in (mnet.backbone, cnet.backbone):
            for layer in backbone.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()


# Run one joint epoch using whole images and cached crops.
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

    for step, (images, labels, patches, valid) in timed_batches(loader, phase):
        targets = labels.flatten().to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            maps, paired = mnet.extract_features(images.to(device, non_blocking=True))
            whole = mnet.classifier(paired).reshape(-1, 5)
            attention, _ = anet(maps.flatten(0, 1))
            crops = cnet(
                patches[0].to(device, non_blocking=True), valid[0].to(device, non_blocking=True), paired.flatten(0, 1)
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


SEEDS = (42, 123, 2026)


# Load checkpoint tensors onto the CPU.
def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


# Read a JSON configuration file.
def config(path):
    return json.loads(path.read_text(encoding="utf-8"))


# Parse the requested action, file locations and training schedule.
def options():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "action",
        choices=["check", "run", "public", "private"],
        nargs="?",
        default="check",
    )
    p.add_argument("--crop-root", type=Path, default=Path("outputs/ensemble_crops"))
    p.add_argument("--outputs", type=Path, default=Path("outputs/independent_ensemble"))
    p.add_argument("--seed42", type=Path, help="Seed 42 best_joint.pt")
    p.add_argument(
        "--m42", type=Path, default=Path("outputs/mnet_10k_gamma03/best_mnet.pt")
    )
    p.add_argument(
        "--a42",
        type=Path,
        default=Path("outputs/anet_from_mnet_10k_gamma03/best_anet.pt"),
    )
    p.add_argument("--cache42", type=Path, default=Path("outputs/cnet_kaggle_cache"))
    p.add_argument(
        "--private42", type=Path, default=Path("outputs/eyepacs_private_eval_cache")
    )
    p.add_argument("--train-dir", type=Path)
    p.add_argument(
        "--test-dir", type=Path, help="Prepared Public images, usually val_492"
    )
    p.add_argument("--raw-train-dir", type=Path)
    p.add_argument("--raw-test-dir", type=Path)
    p.add_argument("--train-labels", type=Path)
    p.add_argument("--solution", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--m-epochs", type=int, default=10)
    p.add_argument("--a-epochs", type=int, default=10)
    p.add_argument("--joint-epochs", type=int, default=3)
    p.add_argument("--m-patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument("--a-patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument(
        "--grad-checkpoint", action="store_true", help="Reduce M-Net activation memory"
    )
    p.add_argument(
        "--only",
        type=int,
        choices=[123, 2026],
        help="Run one new seed only. Score later with public.",
    )
    a = p.parse_args()
    if (
        min(a.m_epochs, a.a_epochs, a.joint_epochs) < 1
        or min(a.workers, a.m_patience, a.a_patience) < 0
    ):
        p.error("Invalid epoch, patience or worker count.")
    if a.only and a.action != "run":
        p.error("--only applies to run.")
    a.crop_root = a.crop_root.resolve()
    a.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return a


# Prefer an explicit path, then an existing candidate or the final fallback.
def choose(path, *choices):
    if path is not None:
        return path
    return next((x for x in choices if x and x.exists()), choices[-1])


# Locate each seed's three checkpoints and crop directory.
def paths(a, seed):
    if seed == 42:
        return a.m42, a.a42, a.seed42, a.cache42
    out = a.outputs / f"seed{seed}"
    return (
        out / "mnet/best_mnet.pt",
        out / "anet/best_anet.pt",
        out / "joint/best_joint.pt",
        a.crop_root / f"seed{seed}",
    )


# Validate seed-42 inputs and resolve training settings and dataset paths.
def setup(a):
    if a.seed42 is None:
        weighted = Path("outputs/joint_kaggle_weighted/best_joint.pt")
        direct = Path("outputs/joint_kaggle_fresh_direct_w4/best_joint.pt")
        a.seed42 = (
            weighted
            if weighted.is_file() and load(weighted).get("anet_scale") == 0.1
            else direct
        )
    for p in (a.seed42, a.m42, a.a42):
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing seed-42 file {p}. See --seed42, --m42 and --a42."
            )
    orig = load(a.seed42)
    a.base = orig["cache_settings"]
    a.scale = orig.get("anet_scale", 1.0)
    if orig.get("seed", 42) != 42 or a.scale not in (1.0, 0.1):
        raise ValueError("Unexpected seed or A-Net training multiplier in seed 42.")
    if "seed" not in orig:
        print(
            "Assuming seed 42 for the legacy checkpoint, based on the original training code."
        )
    print(
        f"Reusing {a.seed42} | training M+{a.scale:g}A+C | inference M+0.1A+C",
        flush=True,
    )
    del orig
    for key, path in (("mnet_sha256", a.m42), ("anet_sha256", a.a42)):
        if sha256(path) != a.base[key]:
            raise ValueError(
                f"{path} is not the original crop-generating checkpoint for this joint run."
            )
    if a.base["split"] != "eyepacs_kaggle_train_public" or any(
        a.base[k] != v
        for k, v in dict(
            whole_size=WHOLE,
            high_size=HIGH,
            patch_size=PATCH,
            suppression_size=SUPPRESS,
            max_crops=MAX_CROPS,
        ).items()
    ):
        raise ValueError("Original split or crop dimensions differ from this pipeline.")
    if a.action != "private" and config(a.cache42 / "settings.json") != a.base:
        raise ValueError("--cache42 must be the original training crop cache.")
    for seed in SEEDS[1:]:
        m, att, j, cache = paths(a, seed)
        if cache.resolve() in (a.cache42.resolve(), a.private42.resolve()) or any(
            p.resolve() in (a.m42.resolve(), a.a42.resolve(), a.seed42.resolve())
            for p in (m, att, j)
        ):
            raise ValueError("New output overlaps seed 42.")
    a.mcfg = dict(
        batch_size=1,
        backbone_lr=1e-4,
        head_lr=1e-3,
        lr_step=10000,
        lr_gamma=0.3,
        accumulation_steps=12,
    )
    a.acfg = dict(lr=1e-5, lr_step=20000, lr_gamma=0.1, accumulation_steps=12)
    a.jcfg = dict(
        rates=[1e-6, 3e-6, 3e-6, 1e-5, 3e-5],
        lr_step=20000,
        lr_gamma=0.1,
        accumulation_steps=12,
        anet_scale=a.scale,
    )
    for path, cfg in ((a.m42.with_name("last_mnet.pt"), a.mcfg), (a.a42, a.acfg)):
        if path.exists():
            saved = load(path).get("settings", {})
            cfg.update({k: saved[k] for k in cfg if k in saved})
    last = a.seed42.with_name("last_joint.pt")
    if last.exists():
        x = load(last)
        if (
            x["cache_settings"] != a.base
            or x.get("anet_scale", 1.0) != a.scale
            or x.get("seed", 42) != 42
        ):
            raise ValueError(
                "Mismatch between seed-42 best and last joint checkpoints."
            )
        a.jcfg.update(
            rates=x["scheduler"]["base_lrs"],
            lr_step=x["scheduler"]["step_size"],
            lr_gamma=x["scheduler"]["gamma"],
            accumulation_steps=x["accumulation_steps"],
        )
        del x
    root = Path("data")
    a.train_labels = choose(
        a.train_labels, Path("trainLabels.csv"), root / "trainLabels.csv"
    )
    if a.train_labels.is_dir():
        a.train_labels /= "trainLabels.csv"
    a.solution = choose(
        a.solution, Path("retinopathy_solution.csv"), root / "retinopathy_solution.csv"
    )
    if sha256(a.solution) != a.base["solution_sha256"]:
        raise ValueError("Use the original retinopathy_solution.csv.")
    if a.action != "private" and sha256(a.train_labels) != a.base["labels_sha256"]:
        raise ValueError("Use the original trainLabels.csv.")
    folders = {}
    mf = a.cache42 / "manifest.jsonl"
    if mf.is_file():
        with mf.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for kind in ("source", "cached"):
                    folders.setdefault(
                        (row["split"], kind), Path(row[kind]["path"]).parent
                    )
                if len(folders) == 4:
                    break
    a.train_dir = choose(
        a.train_dir, folders.get(("train", "cached")), Path("train_492")
    )
    a.test_dir = choose(a.test_dir, folders.get(("val", "cached")), Path("val_492"))
    a.raw_train_dir = choose(
        a.raw_train_dir, folders.get(("train", "source")), Path("train"), root / "train"
    )
    a.raw_test_dir = choose(
        a.raw_test_dir,
        folders.get(("val", "source")),
        Path("test"),
        root / "test",
    )
    if a.action != "public":
        a.crop_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=a.crop_root) as f:
            f.write(b"ok")
    print(f"Device {a.device} | crops {a.crop_root} | weights {a.outputs.resolve()}")
    if a.action in ("check", "run"):
        print(
            "Prepared:",
            a.train_dir,
            a.test_dir,
            "| Raw:",
            a.raw_train_dir,
            a.raw_test_dir,
        )
        print(
            f"M ({a.m_epochs} epochs max) {a.mcfg}\nA ({a.a_epochs} epochs max) {a.acfg}\nJoint ({a.joint_epochs} epochs) {a.jcfg}"
        )
        print(
            f"Free on crop drive: {shutil.disk_usage(a.crop_root).free / 2**30:.1f} GiB",
            flush=True,
        )


# Restore the M-Net and A-Net models used to select crop locations.
def proposal_models(m_path, a_path, device):
    m = MNet(False)
    m.load_state_dict(load(m_path)["model"])
    att = ANet()
    att.load_state_dict(load(a_path)["anet"])
    return m.requires_grad_(False).to(device).eval(), att.requires_grad_(False).to(
        device
    ).eval()


# Build the crop settings for a particular seed.
def settings_for(a, seed):
    m, att, _, _ = paths(a, seed)
    return dict(a.base, mnet_sha256=sha256(m), anet_sha256=sha256(att))


# Generate or reuse each seed's training and validation crops.
def generate(a, seed, train_pairs, val_pairs, originals, settings):
    m_path, a_path, _, output = paths(a, seed)
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "settings.json"
    if marker.exists():
        if config(marker) != settings:
            raise ValueError(
                f"Incompatible crop cache {output}. Use a fresh --crop-root."
            )
    elif any(output.iterdir()):
        raise ValueError(f"Unrecognized nonempty cache {output}")
    else:
        write_json(marker, settings)
    device = a.device
    print(f"Seed {seed} | generating or verifying crops in {output}", flush=True)
    mnet, anet = proposal_models(m_path, a_path, device)
    records = []
    start = perf_counter()
    total = len(train_pairs) + len(val_pairs)
    done = 0
    print(
        f"{device} | {total:,} pairs | retina mask: {settings['retina_mask']}",
        flush=True,
    )

    with torch.inference_mode():
        for split, pairs in (("train", train_pairs), ("val", val_pairs)):
            directory = output / split
            directory.mkdir(exist_ok=True)
            dataset = EyePACSPairs(pairs, training=False, preprocessed=True)
            for index, pair in enumerate(pairs):
                pending = []
                pair_records = [None, None]
                for eye, (cached, grade) in enumerate(pair):
                    eye_id = cached.stem
                    source = originals[split][eye_id]
                    source_info, cached_info = fingerprint(source), fingerprint(cached)
                    marker = directory / f"{eye_id}.json"
                    record = ready_record(
                        marker, source_info, cached_info, grade, split, output
                    )
                    pair_records[eye] = record
                    if record is None:
                        pending.append(
                            (
                                eye,
                                eye_id,
                                grade,
                                source,
                                source_info,
                                cached_info,
                                marker,
                            )
                        )

                if pending:
                    images, _ = dataset[index]
                    features, _ = frozen_features(mnet, images.unsqueeze(0).to(device))
                    _, (_, _, gated) = anet(features)
                    for (
                        eye,
                        eye_id,
                        grade,
                        source,
                        source_info,
                        cached_info,
                        marker,
                    ) in pending:
                        with Image.open(source) as file:
                            high = crop_black_border(file.convert("RGB")).resize(
                                (HIGH, HIGH), Image.Resampling.BILINEAR
                            )
                        eligible = (
                            eligible_locations(high, settings["min_retina_fraction"])
                            if settings["retina_mask"]
                            else None
                        )
                        crops = select_peaks(gated[eye].cpu(), eligible)
                        for number, crop in enumerate(crops, 1):
                            patch = directory / f"{eye_id}_{number}.jpeg"
                            temporary = patch.with_suffix(".tmp")
                            high.crop(crop["box_1230"]).save(
                                temporary, format="JPEG", quality=95
                            )
                            temporary.replace(patch)
                            crop["file"] = patch.relative_to(output).as_posix()
                        record = {
                            "eye_id": eye_id,
                            "grade": grade,
                            "split": split,
                            "source": source_info,
                            "cached": cached_info,
                            "crops": crops,
                        }
                        write_json(marker, record)
                        pair_records[eye] = record

                records.extend(pair_records)
                done += 1
                if done == 1 or done % 100 == 0 or done == total:
                    elapsed = (perf_counter() - start) / 60
                    print(
                        f"{done:,}/{total:,} pairs | elapsed {elapsed:.1f} min",
                        flush=True,
                    )

    manifest = output / "manifest.jsonl"
    temporary = manifest.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    temporary.replace(manifest)
    counts = np.bincount([len(record["crops"]) for record in records], minlength=5)
    print(f"Eyes with 0–4 crops: {counts.tolist()}", flush=True)
    print(
        f"Saved {int(sum(i * n for i, n in enumerate(counts))):,} indexed crops: {manifest}"
    )


# Pair the original private test images with their competition labels.
def private_pairs(solution, raw_dir):
    patients = {}
    public = set()
    with solution.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {name.strip().lower(): name for name in reader.fieldnames or []}
        if not {"image", "level", "usage"} <= columns.keys():
            raise ValueError("Expected solution CSV columns image, level, Usage.")
        for row in reader:
            usage = row[columns["usage"]].strip().lower()
            if usage not in {"public", "private"}:
                continue
            eye_id = Path(row[columns["image"]].strip()).stem
            patient, eye = eye_id.rsplit("_", 1)
            if usage == "public":
                public.add(patient)
                continue
            grade = int(row[columns["level"]])
            eyes = patients.setdefault(patient, {})
            if eye not in {"left", "right"} or eye in eyes or grade not in range(5):
                raise ValueError(f"Invalid or duplicate private label: {eye_id}")
            eyes[eye] = (eye_id, grade)

    if not patients:
        raise ValueError("No Private rows found in the solution CSV.")
    if patients.keys() & public:
        raise ValueError("Public and private labels overlap by patient.")
    paths = index_images(raw_dir)
    pairs = []
    for patient, eyes in sorted(patients.items()):
        if eyes.keys() != {"left", "right"}:
            raise ValueError(f"Incomplete private eye pair: {patient}")
        pair = []
        for eye in ("left", "right"):
            eye_id, grade = eyes[eye]
            if eye_id not in paths:
                raise FileNotFoundError(f"Missing private image {eye_id} in {raw_dir}")
            pair.append((paths[eye_id], grade))
        pairs.append(pair)
    return pairs


# Convert a fundus image to a tensor for whole-image inference.
def image_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


# Extract high-resolution patches at the selected gated-map peaks.
def patches_from_maps(gated, originals, settings):
    patches = {}
    for eye, original in enumerate(originals):
        high = original.resize((HIGH, HIGH), Image.Resampling.BILINEAR)
        eligible = (
            eligible_locations(high, settings["min_retina_fraction"])
            if settings["retina_mask"]
            else None
        )
        for slot, crop in enumerate(select_peaks(gated[eye], eligible)):
            # Match the existing cache's JPEG encoding before C-Net sees the pixels.
            with BytesIO() as encoded:
                high.crop(crop["box_1230"]).save(encoded, format="JPEG", quality=95)
                patches[f"crop_{eye}_{slot}"] = np.frombuffer(
                    encoded.getvalue(), dtype=np.uint8
                )
    return patches


# Construct the cache filename for a patient pair.
def pair_path(cache, index):
    return cache / f"{index:06d}.npz"


@torch.inference_mode()
# Cache private image pairs and patches for later evaluation.
def build_cache(pairs, cache, mnet, anet, settings, device):
    for index, pair in enumerate(pairs, 1):
        target = pair_path(cache, index)
        if not target.exists():
            originals = []
            for path, _ in pair:
                with Image.open(path) as source:
                    originals.append(crop_black_border(source.convert("RGB")))
            whole = torch.stack(
                [
                    image_tensor(
                        image.resize((WHOLE, WHOLE), Image.Resampling.BILINEAR)
                    )
                    for image in originals
                ]
            )
            maps, features = mnet.extract_features(
                whole.unsqueeze(0).to(device).float() / 255.0
            )
            m = mnet.classifier(features).reshape(-1, 5)
            a, (_, _, gated) = anet(maps.flatten(0, 1))
            crops = patches_from_maps(gated.cpu(), originals, settings)
            with tempfile.NamedTemporaryFile(
                dir=cache, suffix=".tmp", delete=False
            ) as stream:
                temporary = Path(stream.name)
            try:
                with temporary.open("wb") as stream:
                    np.savez(
                        stream,
                        whole=whole.numpy(),
                        m=m.argmax(1).cpu().numpy(),
                        ma=(m + a).argmax(1).cpu().numpy(),
                        **crops,
                    )
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        if index == 1 or index % 100 == 0 or index == len(pairs):
            print(f"Private cache {index:,}/{len(pairs):,} pairs ready", flush=True)


# Train or resume one stage and keep its best validation checkpoint.
def fit(a, seed, stage, train, val, settings=None, records=None):
    """Preserve completed epochs and allow changes to the stopping schedule."""
    if seed not in SEEDS[1:]:
        raise ValueError("Training is restricted to new seeds.")
    mp, ap, jp, cache = paths(a, seed)
    best, cfg, epochs, patience, epoch_fn = {
        "mnet": (mp, a.mcfg, a.m_epochs, a.m_patience, m_epoch),
        "anet": (ap, a.acfg, a.a_epochs, a.a_patience, a_epoch),
        "joint": (jp, a.jcfg, a.joint_epochs, 0, joint_epoch),
    }[stage]
    out = best.parent
    last = out / f"last_{stage}.pt"
    recipe = dict(
        seed=seed,
        stage=stage,
        cfg=cfg,
        epochs=epochs,
        patience=patience,
        train=str(a.train_dir.resolve()),
        val=str(a.test_dir.resolve()),
        solution=a.base["solution_sha256"],
        labels=a.base["labels_sha256"],
        parent=sha256(mp) if stage == "anet" else settings,
        workers=a.workers,
    )
    print(f"\nSeed {seed} | {stage} | {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    resume = load(last) if last.exists() else None
    history = []
    best_val, best_epoch, stale = -math.inf, 0, 0
    if resume:
        previous = resume["recipe"]
        changes = {k for k in set(previous) | set(recipe) if previous.get(k) != recipe.get(k)}
        incompatible = changes - {"epochs", "patience"}
        if incompatible:
            raise ValueError(
                f"Settings changed in {out}: {sorted(incompatible)}. "
                "Use the original dataset, workers, learning rates, and checkpoint paths."
            )
        history, best_val, best_epoch, stale = (
            resume[k] for k in ("history", "best", "best_epoch", "stale")
        )
        if not best.exists():
            raise FileNotFoundError(best)
        if resume["epoch"] != len(history) or resume["seed"] != seed:
            raise ValueError(f"Checkpoint history or seed mismatch: {last}")
        if changes:
            print(f"Schedule updated: {previous['epochs']} -> {epochs} total epochs, "
                  f"patience {previous['patience']} -> {patience}. "
                  f"Keeping {len(history)} completed epochs.", flush=True)
        if len(history) > epochs:
            print(f"Warning: {len(history)} epochs already saved, above target {epochs}. "
                  "Keeping the existing best model without rolling back.", flush=True)
        if len(history) >= epochs or (patience and stale >= patience):
            print(f"Already completed | best epoch {best_epoch} | QWK {best_val:.6f}")
            return
        print(f"Resuming seed {seed} {stage} at epoch {len(history)+1}/{epochs}", flush=True)
    elif any(out.iterdir()):
        raise ValueError(
            f"Cannot safely resume {out}. Choose another --outputs folder."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = a.device
    m = MNet(pretrained=stage == "mnet" and resume is None)
    if stage != "mnet":
        m.load_state_dict(load(mp)["model"])
    if stage == "anet":
        m.requires_grad_(False).eval()
    if a.grad_checkpoint and stage != "anet":
        m.backbone.set_grad_checkpointing(True)
    nets = {"model" if stage == "mnet" else "mnet": m}
    if stage != "mnet":
        att = ANet()
        nets["anet"] = att
    if stage == "joint":
        att.load_state_dict(load(ap)["anet"])
        crop = CNet(m.classifier.in_features, pretrained=resume is None)
        nets["cnet"] = crop
    for k, net in nets.items():
        if resume and (stage != "anet" or k == "anet"):
            net.load_state_dict(resume[k])
        net.to(device)
    if stage == "anet":
        groups = [dict(params=att.parameters(), lr=cfg["lr"])]
    else:
        params = [
            m.backbone.parameters(),
            list(m.projection.parameters()) + list(m.classifier.parameters()),
        ]
        if stage == "joint":
            params.extend(
                (
                    att.parameters(),
                    crop.backbone.parameters(),
                    crop.classifier.parameters(),
                )
            )
            rates = cfg["rates"]
        else:
            rates = [cfg["backbone_lr"], cfg["head_lr"]]
        if len(params) != len(rates):
            raise ValueError("Unexpected number of optimizer groups")
        groups = [dict(params=g, lr=lr) for g, lr in zip(params, rates)]
    opt = torch.optim.SGD(groups, lr=groups[0]["lr"], momentum=0.9)
    sch = torch.optim.lr_scheduler.StepLR(
        opt, step_size=cfg["lr_step"], gamma=cfg["lr_gamma"]
    )
    if resume:
        opt.load_state_dict(resume["optimizer"])
        sch.load_state_dict(resume["scheduler"])
        random.setstate(resume["python_rng"])
        torch.set_rng_state(resume["torch_rng"])
        if device.type == "cuda" and resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"])
        del resume
    counts = Counter(g for pair in train for _, g in pair)
    if min(counts[g] for g in GRADES) == 0:
        raise ValueError("Training split lacks a grade")
    freq = torch.tensor([counts[g] for g in GRADES], dtype=torch.float32, device=device)
    weights = freq.rsqrt()
    weights /= (weights * freq).sum() / freq.sum()
    loss = nn.CrossEntropyLoss(weight=weights, reduction="none")

    # Build the whole-image or crop dataset required by this training stage.
    def dataset(pairs, augment):
        if stage == "joint":
            # Windows workers receive a copy of the dataset. Send only the
            # crop filenames for this split, not the complete training manifest.
            files = {p.stem: {"crops": [{"file": c["file"]} for c in records[p.stem]["crops"]]}
                     for pair in pairs for p, _ in pair}
            return CropPairs(pairs, files, cache, augment)
        return EyePACSPairs(pairs, training=augment, preprocessed=True)

    opts = dict(
        batch_size=cfg.get("batch_size", 1),
        num_workers=a.workers,
        persistent_workers=(a.workers > 0),
        pin_memory=device.type == "cuda",
    )
    tr = DataLoader(dataset(train, True), shuffle=True, **opts)
    va = DataLoader(dataset(val, False), **opts)
    print(f"Device {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'} | "
          f"workers {tr.num_workers} | persistent {tr.persistent_workers} | "
          f"batch {tr.batch_size} | grad checkpoint {a.grad_checkpoint and stage != 'anet'}",
          flush=True)
    if stage == "mnet":
        print(f"Prepared M-Net training images: {a.train_dir} | Public: {a.test_dir}", flush=True)
        original_log = a.m42.with_name("history.csv")
        if original_log.is_file():
            with original_log.open(newline="", encoding="utf-8-sig") as stream:
                seconds = [float(row["seconds"]) for row in csv.DictReader(stream)
                           if row.get("seconds", "").replace(".", "", 1).isdigit()]
            if seconds:
                print(f"Seed 42 recorded median full epoch: {np.median(seconds)/60:.1f} min", flush=True)
    extra = {"anet_scale": a.scale} if stage == "joint" else {}
    print(f"Schedule: {epochs} total epochs | "
          f"early stopping {'off' if not patience else 'patience ' + str(patience)}", flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        progress = EpochProgress(epoch, epochs, len(tr) + len(va), 50)
        t = epoch_fn(
            *nets.values(),
            tr,
            device,
            loss,
            progress,
            optimizer=opt,
            scheduler=sch,
            accumulation=cfg["accumulation_steps"],
            **extra,
        )
        val_start = perf_counter()
        v = epoch_fn(
            *nets.values(), va, device, loss, progress, offset=len(tr), **extra
        )
        end = perf_counter()
        elapsed = end - progress.started
        print(f"\nEpoch {epoch} timing | train {(val_start-progress.started)/60:.2f} min | "
              f"validation {(end-val_start)/60:.2f} min | total {elapsed/60:.2f} min", flush=True)
        if not math.isfinite(v[1]):
            raise FloatingPointError("Validation QWK undefined")
        history.append(
            dict(
                epoch=epoch,
                train_loss=t[0],
                train_qwk=t[1],
                val_loss=v[0],
                val_qwk=v[1],
                lr=opt.param_groups[0]["lr"],
            )
        )
        print(
            f"\nSeed {seed} | {stage} epoch {epoch} | train QWK {t[1]:.6f} | Public QWK {v[1]:.6f}",
            flush=True,
        )
        state = {
            k: n.state_dict() for k, n in nets.items() if stage != "anet" or k == "anet"
        }
        state.update(epoch=epoch, seed=seed, val_qwk=v[1], recipe=recipe, settings=cfg)
        if stage == "joint":
            state.update(cache_settings=settings, anet_scale=a.scale)
        if v[1] > best_val:
            best_val, best_epoch, stale = v[1], epoch, 0
            save_checkpoint(state, best)
        else:
            stale += 1
        save_checkpoint(
            dict(
                **state,
                optimizer=opt.state_dict(),
                scheduler=sch.state_dict(),
                best=best_val,
                best_epoch=best_epoch,
                stale=stale,
                history=history,
                python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            ),
            last,
        )
        timing = out / "timing.csv"
        with timing.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["epoch", "train_seconds", "validation_seconds", "total_seconds"])
            writer.writerow([epoch, round(val_start-progress.started, 3), round(end-val_start, 3), round(elapsed, 3)])
        print(f"Saved epoch {epoch} to {last}", flush=True)
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        save_curves(history, out / "training_curves.png", best_epoch)
        if patience and stale >= patience:
            break
    print(
        f"Seed {seed} | {stage} best epoch {best_epoch}, QWK {best_val:.6f}", flush=True
    )


# Prepare private evaluation inputs for one ensemble member.
def prepare_private(a, seed, pairs, settings):
    mp, ap, _, _ = paths(a, seed)
    cache = a.crop_root / f"seed{seed}" / "private"
    reuse = seed == 42 and (a.private42 / "settings.json").is_file()
    if reuse:
        cache = a.private42
    meta = dict(
        version=1,
        settings=settings,
        raw_root=str(a.raw_test_dir.resolve()),
        pairs=[
            [
                [str(p.resolve()), g, p.stat().st_size, p.stat().st_mtime_ns]
                for p, g in pair
            ]
            for pair in pairs
        ],
    )
    marker = cache / "settings.json"
    if marker.exists():
        if config(marker) != meta:
            raise ValueError(f"Private data or checkpoint mismatch in {cache}")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        if any(cache.iterdir()):
            raise ValueError(f"Unrecognized cache {cache}")
        write_json(marker, meta)
    if not all(pair_path(cache, i).is_file() for i in range(1, len(pairs) + 1)):
        if reuse:
            raise ValueError(
                "Seed 42 Private cache incomplete. Specify --private42 with an unused path to rebuild on the crop drive."
            )
        print(f"Seed {seed} | generating Private cache {cache}", flush=True)
        m, att = proposal_models(mp, ap, a.device)
        build_cache(pairs, cache, m, att, settings, a.device)
    return cache


# Read a private eye pair and its cached crop data.
def private_pair(path):
    crops = torch.zeros((2, MAX_CROPS, 3, PATCH, PATCH), dtype=torch.uint8)
    valid = torch.zeros((2, MAX_CROPS), dtype=torch.bool)
    with np.load(path, allow_pickle=False) as rec:
        images = torch.from_numpy(rec["whole"]).float() / 255.0
        # The old m and ma fields are hard grades. Recompute logits instead.
        for eye in range(2):
            for slot in range(MAX_CROPS):
                key = f"crop_{eye}_{slot}"
                if key in rec:
                    with Image.open(BytesIO(rec[key].tobytes())) as im:
                        crops[eye, slot] = torch.from_numpy(
                            np.array(im.convert("RGB"))
                        ).permute(2, 0, 1)
                    valid[eye, slot] = True
    return images, crops, valid


# Restore all three networks from a seed's joint checkpoint.
def joint_models(a, seed, settings):
    path = paths(a, seed)[2]
    state = load(path)
    if (
        state.get("seed", 42) != seed
        or state["cache_settings"] != settings
        or state.get("anet_scale", 1.0) != a.scale
    ):
        raise ValueError(f"Joint checkpoint, seed or crop generator mismatch at {path}")
    m, att = MNet(False), ANet()
    c = CNet(m.classifier.in_features, pretrained=False)
    for k, net in zip(("mnet", "anet", "cnet"), (m, att, c)):
        net.load_state_dict(state[k])
        net.to(a.device).eval()
    return m, att, c


@torch.inference_mode()
# Combine the three branches and convert the logits to grade probabilities.
def predict(nets, images, patches, valid, device):
    m, att, c = nets
    maps, paired = m.extract_features(images.unsqueeze(0).to(device))
    whole = m.classifier(paired).reshape(2, 5)
    attention, _ = att(maps.flatten(0, 1))
    crop = c(patches.to(device), valid.to(device), paired.flatten(0, 1))
    probs = (whole + 0.1 * attention + crop).float().softmax(dim=-1).cpu().numpy()
    if probs.shape != (2, 5) or not np.isfinite(probs).all():
        raise ValueError("Invalid per-eye probabilities")
    return probs


# Collect per-image probabilities for one seed on the requested split.
def member_probs(a, seed, pairs, private):
    settings = settings_for(a, seed)
    if private:
        cache = prepare_private(a, seed, pairs, settings)
    else:
        cache = paths(a, seed)[3]
        if config(cache / "settings.json") != settings:
            raise ValueError(f"Different crop weights at {cache}")
        records = {}
        with (cache / "manifest.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                if r["split"] != "val":
                    continue
                if r["eye_id"] in records:
                    raise ValueError("Duplicate validation crop record")
                records[r["eye_id"]] = r
        if {k: v["grade"] for k, v in records.items()} != {
            p.stem: g for row in pairs for p, g in row
        }:
            raise ValueError(f"Public labels or IDs mismatched at {cache}")
        dataset = CropPairs(pairs, records, cache, False)
    nets = joint_models(a, seed, settings)
    print(f"Scoring seed {seed} with {cache}", flush=True)
    results = {}
    for i, pair in enumerate(pairs, 1):
        if private:
            images, patches, valid = private_pair(pair_path(cache, i))
        else:
            images, _, patches, valid = dataset[i - 1]
        probs = predict(nets, images, patches, valid, a.device)
        for (path, grade), v in zip(pair, probs):
            if path.stem in results:
                raise ValueError(f"Duplicate eye ID {path.stem}")
            results[path.stem] = v
        if i % 200 == 0 or i == len(pairs):
            print(f"Seed {seed} | {i:,}/{len(pairs):,} pairs", flush=True)
    return results


# Average member probabilities and export predictions and QWK scores.
def evaluate(a, pairs, private=False):
    split = "private" if private else "public"
    ids, labels = zip(*[(p.stem, y) for row in pairs for p, y in row])
    predictions = []
    # One network at a time so all three backbones do not have to fit together.
    for seed in SEEDS:
        values = member_probs(a, seed, pairs, private)
        predictions.append(np.stack([values[k] for k in ids]))
        del values
        release()
    members = np.stack(predictions, axis=1)
    all_probs = np.concatenate([members, members.mean(axis=1, keepdims=True)], axis=1)
    grades = all_probs.argmax(axis=2)
    names = ["seed42", "seed123", "seed2026", "ensemble"]
    scores = {name: qwk(labels, col) for name, col in zip(names, grades.T)}
    for name, value in scores.items():
        print(f"{split} {name} QWK = {value:.6f}")
    a.outputs.mkdir(parents=True, exist_ok=True)
    dest = a.outputs / f"{split}_predictions.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["image", "level", *names, *[f"{n}_p{i}" for n in names for i in GRADES]]
        )
        for key, y, pred, prob in zip(ids, labels, grades, all_probs):
            writer.writerow([key, y, *pred, *prob.flatten()])
    tmp.replace(dest)
    write_json(a.outputs / f"{split}_qwk.json", scores)
    print(f"Saved {dest}")


# Release unused objects and cached GPU memory between runs.
def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Check seed-42 data and model compatibility with a forward pass.
def check_original(a, train, val):
    records, _ = read_cache(
        a.cache42, "manifest.jsonl", (("train", train), ("val", val)), False
    )
    dataset = CropPairs(val, records, a.cache42, False)
    item = next(
        (
            i
            for i, row in enumerate(val)
            if any(records[p.stem]["crops"] for p, _ in row)
        ),
        0,
    )
    images, _, patches, valid = dataset[item]
    nets = joint_models(a, 42, a.base)
    predict(nets, images, patches, valid, a.device)
    del nets
    m, att = proposal_models(a.m42, a.a42, a.device)
    with torch.inference_mode():
        maps, _ = frozen_features(m, images.unsqueeze(0).to(a.device))
        _, (_, _, gated) = att(maps)
        select_peaks(gated[0].cpu())
    print(
        "Seed 42, split, cache files and forward passes checked. No training performed.",
        flush=True,
    )


# Dispatch input checks, staged training or split-specific evaluation.
def main():
    a = options()
    setup(a)
    if a.action in ("private", "public"):
        for seed in SEEDS:
            for file in paths(a, seed)[:3]:
                if not file.is_file():
                    raise FileNotFoundError(file)
    if a.action == "private":
        pairs = private_pairs(a.solution, a.raw_test_dir)
        if len(pairs) * 2 != EXPECTED_EYES["Private"]:
            raise ValueError("Incorrect number of Private eyes")
        evaluate(a, pairs, True)
        return
    train, val = load_official_splits(
        a.train_dir, a.test_dir, a.train_labels, a.solution
    )
    if a.action == "public":
        evaluate(a, val)
        return
    originals = {
        "train": index_images(a.raw_train_dir),
        "val": index_images(a.raw_test_dir),
    }
    for split, rows in (("train", train), ("val", val)):
        for row in rows:
            for path, _ in row:
                if path.stem not in originals[split]:
                    raise FileNotFoundError(f"Missing raw {split} image {path.stem}")
    check_original(a, train, val)
    release()
    if a.action == "check":
        return
    for seed in [a.only] if a.only else SEEDS[1:]:
        for stage in ("mnet", "anet"):
            fit(a, seed, stage, train, val)
            release()
        settings = settings_for(a, seed)
        generate(a, seed, train, val, originals, settings)
        release()
        records, _ = read_cache(
            paths(a, seed)[3], "manifest.jsonl", (("train", train), ("val", val)), False
        )
        fit(a, seed, "joint", train, val, settings, records)
        del records
        release()
    if not a.only:
        evaluate(a, val)


if __name__ == "__main__":
    main()
