"""Cache fixed C-Net patch proposals from frozen M-Net and A-Net checkpoints."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dataset import EyePACSPairs, crop_black_border, index_images, load_official_splits
from model import ANet, MNet, frozen_features

WHOLE = 492
HIGH = 1230
PATCH = 384
SUPPRESS = 200
MAX_CROPS = 4


# Map 492-grid positions to crop starts on the 1230 image.
def patch_starts():
    centers = ((np.arange(WHOLE) + 0.5) * HIGH / WHOLE).astype(np.int32)
    return np.clip(centers - PATCH // 2, 0, HIGH - PATCH)


# Check which crop centers and patches pass the brightness filter.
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


# Select up to four positive peaks across grades 1–4 and suppress nearby peaks.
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


# Record the image path, size and modification time to detect changes.
def fingerprint(path):
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
    }


# Calculate a file hash to detect changes in labels or model weights.
def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Save JSON through a temporary file to avoid incomplete writes.
def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


# Return a reusable crop record or None if the eye needs processing.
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


class CropPairs(EyePACSPairs):
    # Set up the paired dataset, crop cache and augmentation options.
    def __init__(self, pairs, records, cache, augment):
        super().__init__(pairs, training=False, preprocessed=True)
        self.records = records
        self.cache = cache
        self.augment = augment

    # Load both eyes, their grades, saved patches and valid patch mask.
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


# Check saved crop records against the dataset and return complete pairs.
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


# Run frozen M-Net and A-Net, save high-resolution crops and index them.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--raw-train-dir", type=Path, help="Defaults to ROOT/train.")
    parser.add_argument("--raw-test-dir", type=Path, help="Defaults to ROOT/test.")

    parser.add_argument(
        "--output", type=Path, default=Path("outputs/cnet_kaggle_cache")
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
    parser.add_argument("--retina-mask", action="store_true")
    parser.add_argument("--min-retina-fraction", type=float, default=0.85)
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=0,
        help="Maximum pairs per split for a trial. Zero processes all.",
    )
    args = parser.parse_args()
    if args.limit_pairs < 0 or not 0 < args.min_retina_fraction <= 1:
        parser.error("Use a nonnegative pair limit and a retina fraction in (0, 1].")

    root = args.root
    output = root / args.output
    labels = args.train_labels or root / "trainLabels.csv"
    if labels.is_dir():
        labels /= "trainLabels.csv"
    solution = args.solution or root / "retinopathy_solution.csv"
    train_pairs, val_pairs = load_official_splits(
        args.train_dir, args.test_dir, labels, solution
    )
    if args.limit_pairs:
        train_pairs = train_pairs[: args.limit_pairs]
        val_pairs = val_pairs[: args.limit_pairs]

    originals = {
        "train": index_images(args.raw_train_dir or root / "train"),
        "val": index_images(args.raw_test_dir or root / "test"),
    }
    for split_name, pairs in (("train", train_pairs), ("val", val_pairs)):
        missing = [
            path.stem
            for pair in pairs
            for path, _ in pair
            if path.stem not in originals[split_name]
        ]
        if missing:
            parser.error(
                f"Missing {len(missing)} raw {split_name} images. Examples: {missing[:5]}"
            )

    m_path = root / args.mnet_checkpoint
    a_path = root / args.anet_checkpoint
    settings = {
        "version": 2,
        "split": "eyepacs_kaggle_train_public",
        "solution_sha256": sha256(solution),
        "mnet_sha256": sha256(m_path),
        "anet_sha256": sha256(a_path),
        "labels_sha256": sha256(labels),
        "whole_size": WHOLE,
        "high_size": HIGH,
        "patch_size": PATCH,
        "suppression_size": SUPPRESS,
        "max_crops": MAX_CROPS,
        "retina_mask": args.retina_mask,
        "min_retina_fraction": args.min_retina_fraction if args.retina_mask else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    config = output / "settings.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != settings:
        parser.error(
            "Cache settings or checkpoint contents changed. Choose a new --output."
        )
    write_json(config, settings)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mnet = MNet(pretrained=False)
    mnet.load_state_dict(
        torch.load(m_path, map_location="cpu", weights_only=True)["model"]
    )
    mnet.requires_grad_(False).to(device).eval()
    anet = ANet()
    anet.load_state_dict(
        torch.load(a_path, map_location="cpu", weights_only=True)["anet"]
    )
    anet.requires_grad_(False).to(device).eval()

    records = []
    start = perf_counter()
    total = len(train_pairs) + len(val_pairs)
    done = 0
    print(f"{device} | {total:,} pairs | retina mask: {args.retina_mask}", flush=True)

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
                            eligible_locations(high, args.min_retina_fraction)
                            if args.retina_mask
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

    manifest = output / (
        "trial_manifest.jsonl" if args.limit_pairs else "manifest.jsonl"
    )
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


if __name__ == "__main__":
    main()
