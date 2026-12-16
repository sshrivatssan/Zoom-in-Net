import argparse
import csv
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset

EXPECTED_EYES = {"Train": 35_126, "Public": 10_906, "Private": 42_670}


# Group DR grades by split, patient and eye.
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


# Map each image ID to its file path.
def index_images(image_dir):
    paths = {}
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in paths:
                raise ValueError(f"Multiple images for {path.stem} in {image_dir}")
            paths[path.stem] = path

    return paths


# Pair each patient's left and right images with their grades.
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


# Check split sizes, patient overlap and missing eyes before pairing.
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


# Crop the black border around the largest foreground region.
def crop_black_border(image):
    # Find the retinal field in grayscale and crop the original RGB image.
    gray = np.asarray(image.convert("L"))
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


# Check that the file is a readable 492 × 492 RGB image.
def ready_image(path):
    if path is None:
        return False
    try:
        with Image.open(path) as image:
            if image.size != (492, 492) or image.mode != "RGB":
                return False
            image.load()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


# Crop, resize and save one fundus image.
def preprocess_image(source, target):
    with Image.open(source) as original:
        image = crop_black_border(original.convert("RGB"))
        image = image.resize((492, 492), Image.Resampling.BILINEAR)
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if target.suffix.lower() == ".png":
            image.save(temporary, format="PNG", compress_level=1)
        else:
            image.save(temporary, format="JPEG", quality=98, subsampling=0)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


# Cache validation images and return their paths with grades.
def prepare_public_validation(pairs, directory):
    """Support the training script's existing Public-pair cache API."""
    directory.mkdir(parents=True, exist_ok=True)
    existing = index_images(directory)
    cached_pairs = []
    for pair in pairs:
        cached = []
        for source, grade in pair:
            if source.parent.resolve() == directory.resolve():
                raise ValueError("Use separate raw and processed directories.")
            target = existing.get(source.stem, directory / (source.stem + ".png"))
            if (
                not ready_image(target)
                or target.stat().st_mtime_ns < source.stat().st_mtime_ns
            ):
                preprocess_image(source, target)
            cached.append((target, grade))
        cached_pairs.append(tuple(cached))
    return cached_pairs


# Reuse valid images and rebuild missing or invalid ones.
def check_and_prepare(split, partition, raw_dir, output):
    if raw_dir.resolve() == output.resolve():
        raise ValueError("Use separate raw and processed directories.")
    output.mkdir(parents=True, exist_ok=True)
    existing = index_images(output)
    raw = None
    reused = rebuilt = 0
    missing = []
    total = sum(len(eyes) for eyes in partition.values())
    if not total:
        raise ValueError(f"No {split} eyes listed in the CSV.")
    print(f"Checking {total:,} {split} images in {output}", flush=True)
    for eyes in partition.values():
        for image_id, _ in eyes.values():
            target = existing.get(image_id)
            if ready_image(target):
                reused += 1
            else:
                if raw is None:
                    raw = index_images(raw_dir) if raw_dir.is_dir() else {}
                source = raw.get(image_id)
                if source is None:
                    missing.append(image_id)
                else:
                    target = target or output / (source.stem + ".png")
                    preprocess_image(source, target)
                    rebuilt += 1
            checked = reused + rebuilt + len(missing)
            if checked % 500 == 0 or checked == total:
                print(
                    f"{split} {checked:,}/{total:,} | reused {reused:,} | "
                    f"prepared {rebuilt:,} | missing originals {len(missing):,}",
                    flush=True,
                )
    if missing:
        print(
            f"{split}: need {len(missing):,} originals in {raw_dir}, "
            f"including {', '.join(missing[:5])}.",
            flush=True,
        )
    return not missing


class EyePACSPairs(Dataset):
    # Store patient pairs and preprocessing and augmentation settings.
    def __init__(self, pairs, training=False, preprocessed=False):
        self.preprocessed = preprocessed
        self.pairs = pairs
        self.training = training

    # Return the number of patient pairs.
    def __len__(self):
        return len(self.pairs)

    # Load both eyes and return image and grade tensors.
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


# Prepare the training and validation folders from command-line inputs.
def main():
    parser = argparse.ArgumentParser(
        description="Check and complete EyePACS train_492 and val_492."
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Raw test folder beside train_492 and val_492.",
    )
    parser.add_argument(
        "--solution", type=Path, required=True, help="Path to retinopathy_solution.csv."
    )
    parser.add_argument(
        "--train-labels",
        type=Path,
        help="Defaults to trainLabels.csv beside the solution CSV.",
    )
    parser.add_argument(
        "--raw-train-dir", type=Path, help="Defaults to train beside the label CSV."
    )
    args = parser.parse_args()
    root = args.test_dir.resolve().parent
    labels = args.train_labels or args.solution.parent / "trainLabels.csv"
    raw_train = args.raw_train_dir or args.solution.parent / "train"
    train = read_labels(labels)["Train"]
    public = read_labels(args.solution, competition=True)["Public"]
    train_ready = check_and_prepare("Train", train, raw_train, root / "train_492")
    val_ready = check_and_prepare("Public", public, args.test_dir, root / "val_492")
    if not (train_ready and val_ready):
        parser.exit(1, "Supply the missing originals and run again to finish.\n")
    print("Ready: train_492 and val_492 are complete for the supplied labels.")


if __name__ == "__main__":
    main()
