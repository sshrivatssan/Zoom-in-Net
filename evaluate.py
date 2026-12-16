"""Evaluate fixed Zoom-in-Net checkpoints on the labelled EyePACS public or private split."""

import argparse
import csv
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from crops import (
    MAX_CROPS,
    PATCH,
    WHOLE,
    crop_black_border,
    index_images,
    sha256,
)

from model import ANet, MNet

from utils import (
    image_tensor,
    joint,
    load_file,
    load_weights,
    make_c,
    patches_from_maps,
    qwk,
    score,
)


# Load public or private EyePACS labels and pair both eyes of each patient.
def split_pairs(solution, raw_dir, split):
    patients = {}
    other = set()

    with solution.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)

        columns = {
            name.strip().lower(): name
            for name in reader.fieldnames or []
        }

        if not {"image", "level", "usage"} <= columns.keys():
            raise ValueError(
                "Expected solution CSV columns image, level, Usage."
            )

        for row in reader:
            usage = row[columns["usage"]].strip().lower()

            if usage not in {"public", "private"}:
                continue

            eye_id = Path(row[columns["image"]].strip()).stem

            patient, eye = eye_id.rsplit("_", 1)

            if usage != split:
                other.add(patient)
                continue

            grade = int(row[columns["level"]])

            eyes = patients.setdefault(patient, {})

            if eye not in {"left", "right"} or eye in eyes or grade not in range(5):
                raise ValueError(
                    f"Invalid or duplicate {split} label: {eye_id}"
                )

            eyes[eye] = (eye_id, grade)

    if not patients:
        raise ValueError(
            f"No {split} rows found in the solution CSV."
        )

    if patients.keys() & other:
        raise ValueError("Public and {split} labels overlap by patient.")

    paths = index_images(raw_dir)

    pairs = []

    for patient, eyes in sorted(patients.items()):
        if eyes.keys() != {"left", "right"}:
            raise ValueError(
                f"Incomplete {split} eye pair: {patient}"
            )

        pair = []

        for eye in ("left", "right"):
            eye_id, grade = eyes[eye]

            if eye_id not in paths:
                raise FileNotFoundError(
                    f"Missing {split} image {eye_id} in {raw_dir}"
                )

            pair.append((paths[eye_id], grade))

        pairs.append(pair)

    return pairs


names = [
    "Standalone M",
    "Frozen M+A",
    "Separate M+A+C",
    "Joint M+A+C",
    "Weighted training M+0.1A+C",
    "Weighted inference M+0.1A+C",
]

paths = [
    Path("outputs") / x
    for x in (
        "mnet_10k_gamma03/best_mnet.pt",
        "anet_from_mnet_10k_gamma03/best_anet.pt",
        "cnet_kaggle/best_cnet.pt",
        "joint_kaggle_fresh_direct_w4/best_joint.pt",
        "joint_kaggle_weighted_a010/best_joint.pt",
    )
]


# Display evaluation messages in the terminal and save them to a log file.
class Tee:

    # Initialize the terminal stream and log file.
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    # Write each message to both the terminal and log file.
    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()
        return len(s)

    # Flush pending output from both streams.
    def flush(self):
        self.stream.flush()
        self.log.flush()


# Evaluate six Zoom-in-Net configurations and save predictions and QWK scores.
@torch.inference_mode()
def run(args, out):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device, "Output:", out.resolve())

    if args.cnet:
        paths[2] = args.cnet

    for path in paths + [args.solution]:
        if not path.is_file():
            raise FileNotFoundError(path.resolve())

        print(path, sha256(path))

    ck = load_file(paths[3])

    settings = ck["cache_settings"]

    for key, path in zip(
        ["mnet_sha256", "anet_sha256", "solution_sha256"],
        [paths[0], paths[1], args.solution],
    ):
        if settings[key] != sha256(path):
            raise ValueError("Hash mismatch: " + str(path))

    # Verify crop settings, A-Net weighting and optional validation scores.
    def verify(d, i, expected, scale):
        print(
            paths[i],
            "epoch",
            d.get("epoch"),
            "validation QWK",
            d.get("val_qwk")
        )

        if (
            d["cache_settings"] != settings
            or abs(d.get("anet_scale", 1.0) - scale) > 1e-6
        ):
            raise ValueError(
                "Incompatible crop settings or A-Net scale: "
                + str(paths[i])
            )

        if args.verify_original and abs(float(d["val_qwk"]) - expected) > 0.000002:
            raise ValueError(
                "Unexpected validation score. Check checkpoint: "
                + str(paths[i])
            )

    verify(ck, 3, 0.775282, 1.0)

    if not args.raw_test_dir.is_dir():
        raise FileNotFoundError(
            "Specify --raw-test-dir with the original test folder: "
            + str(args.raw_test_dir)
        )

    pairs = split_pairs(
        args.solution,
        args.raw_test_dir,
        args.split
    )

    expected_pairs = {
        "public": 5453,
        "private": 21335
    }[args.split]

    if len(pairs) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} {args.split} pairs, got {len(pairs)}"
        )

    print(args.split, "pairs", len(pairs))

    equal = joint(ck, device)

    del ck

    ck = load_file(paths[4])

    verify(ck, 4, 0.777009, 0.1)

    weighted = joint(ck, device)

    del ck

    m = load_weights(
        MNet(pretrained=False),
        load_file(paths[0])["model"],
        device
    )

    a = load_weights(
        ANet(),
        load_file(paths[1])["anet"],
        device
    )

    ck = load_file(paths[2])

    verify(ck, 2, 0.776098, 1.0)

    c = make_c(
        m.classifier.in_features,
        ck,
        device
    )

    del ck

    actual = []

    preds = [[] for _ in names]

    start = time.monotonic()

    with (out / "predictions.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)

        writer.writerow(["image", "true_grade"] + names)

        for i, pair in enumerate(pairs, 1):
            originals = []

            for path, grade in pair:
                with Image.open(path) as img:
                    originals.append(
                        crop_black_border(img.convert("RGB"))
                    )

            x = (
                torch.stack(
                    [
                        image_tensor(
                            im.resize(
                                (WHOLE, WHOLE),
                                Image.Resampling.BILINEAR
                            )
                        )
                        for im in originals
                    ]
                )
                .unsqueeze(0)
                .to(device)
                .float()
                / 255.0
            )

            maps, f = m.extract_features(x)

            z = m.classifier(f).reshape(-1, 5)

            y, (_, _, g) = a(maps.flatten(0, 1))

            crops = patches_from_maps(
                g.cpu(),
                originals,
                settings
            )

            p = torch.zeros(
                (2, MAX_CROPS, 3, PATCH, PATCH),
                dtype=torch.uint8
            )

            v = torch.zeros(
                (2, MAX_CROPS),
                dtype=torch.bool
            )

            for eye in range(2):
                for slot in range(MAX_CROPS):
                    key = f"crop_{eye}_{slot}"

                    if key in crops:
                        with Image.open(BytesIO(crops[key].tobytes())) as img:
                            p[eye, slot] = image_tensor(
                                img.convert("RGB")
                            )

                        v[eye, slot] = True

            p, v = p.to(device), v.to(device)

            separate = z + y + c(
                p,
                v,
                f.flatten(0, 1)
            )

            j, b, d = score(equal, x, p, v)

            w, h, t = score(weighted, x, p, v)

            logits = torch.stack(
                [
                    z,
                    z + y,
                    separate,
                    j + b + d,
                    w + 0.1 * h + t,
                    j + 0.1 * b + d
                ]
            )

            if not torch.isfinite(logits).all():
                raise ValueError(
                    f"Invalid logits at pair {i}"
                )

            batch = logits.argmax(-1).tolist()

            for dst, values in zip(preds, batch):
                dst.extend(values)

            for eye, (path, grade) in enumerate(pair):
                actual.append(grade)

                writer.writerow(
                    [path.stem, grade]
                    + [values[eye] for values in batch]
                )

            if i in (1, 10, len(pairs)) or i % 100 == 0:
                stream.flush()

                print(
                    f"{i:,}/{len(pairs):,} pairs | "
                    f"estimated minutes remaining "
                    f"{(time.monotonic() - start) * (len(pairs) - i) / i / 60:.1f}",
                    flush=True,
                )

    rows = [
        (
            name,
            len(actual),
            f"{qwk(actual, values):.6f}"
        )
        for name, values in zip(names, preds)
    ]

    with (
        out
        / (
            "test_results.csv"
            if args.split == "private"
            else "validation_results.csv"
        )
    ).open("x", newline="") as stream:

        writer = csv.writer(stream)

        writer.writerow(
            [
                "configuration",
                args.split + "_images",
                "test_qwk"
                if args.split == "private"
                else "validation_qwk",
            ]
        )

        writer.writerows(rows)

    for row in rows:
        print(*row)

    print("Saved:", out.resolve())


# Configure checkpoint paths, select the evaluation split and save execution logs.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-test-dir",
        type=Path,
        default=Path("test")
    )

    parser.add_argument(
        "--solution",
        type=Path,
        default=Path("retinopathy_solution.csv")
    )

    parser.add_argument(
        "--cnet",
        type=Path
    )

    parser.add_argument(
        "--verify-original",
        action="store_true",
        help="Also require the recorded validation scores.",
    )

    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("outputs")
    )

    parser.add_argument(
        "--split",
        choices=["public", "private"],
        default="private"
    )

    args = parser.parse_args()

    paths = [
        args.checkpoint_root / p.relative_to("outputs")
        for p in paths
    ]

    folder = (
        Path("outputs")
        / (args.split + "_eval_final")
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    folder.mkdir(parents=True)

    with (folder / "evaluation_log.txt").open(
        "x", encoding="utf8"
    ) as log:

        with (
            redirect_stdout(Tee(sys.stdout, log)),
            redirect_stderr(Tee(sys.stderr, log)),
        ):
            try:
                run(args, folder)

            except Exception:
                import traceback

                traceback.print_exc()
                sys.exit(1)