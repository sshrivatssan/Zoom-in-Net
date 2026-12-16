import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

# Save figures without opening a graphical window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Plot M-Net loss and quadratic weighted kappa (QWK) against epoch.
def mnet_curves(history, path, best_epoch):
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
        # Mark the best validation QWK epoch
        if best_epoch is not None:
            axis.axvline(
                best_epoch, color="gray", linestyle="--", label="Best validation QWK"
            )
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=0.2)
        axis.legend()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()



def locate(record, folder, field):
    p = Path(record[field]["path"])
    if p.is_file():
        return p
    for ext in dict.fromkeys([p.suffix, ".jpeg", ".png", ".jpg"]):
        candidate = folder / (record["eye_id"] + ext)
        if candidate.is_file():
            return candidate
    return None


# Group public validation records by patient ID and eye side.
def read_public(cache):
    patients = {}
    with (cache / "manifest.jsonl").open(encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["split"] != "val":
                continue
            pid, side = r["eye_id"].rsplit("_", 1)
            if not re.fullmatch("[0-9]+", pid) or side not in ("left", "right"):
                raise ValueError(r["eye_id"])
            patients.setdefault(pid, {})[side] = r
    if not patients:
        raise ValueError("No public validation records in manifest.jsonl")
    return patients


# Select five eyes per true grade from 25 different patients.
def select(patients, args):
    rng = random.Random(args.seed)
    # Build one candidate list per grade. Require both eyes and four crops on the selected side.
    choices = [[] for _ in range(5)]
    for pid in sorted(patients):
        pair = patients[pid]
        if len(pair) != 2:
            continue
        for side in ("left", "right"):
            r = pair[side]
            if len(r["crops"]) == 4:
                choices[int(r["grade"])].append((pid, side))
    for options in choices:
        rng.shuffle(options)
    # Bipartite matching prevents a patient with two different grades being used twice.
    owners, selected, checked = {}, {}, {}

    # Check both input paths and the selected eye's four crop boxes and files.
    def valid(pid, side):
        key = (pid, side)
        if key in checked:
            return checked[key]
        pair = patients[pid]
        ok = all(locate(x, args.val_dir, "cached") for x in pair.values())
        # Each box must fit inside the 1230 grid and measure 384 by 384.
        for c in pair[side]["crops"]:
            x, y, u, v = c["box_1230"]
            ok = (
                ok
                and 0 <= x < u <= 1230
                and 0 <= y < v <= 1230
                and u - x == v - y == 384
            )
            if not ok or not (args.cache / c["file"]).is_file():
                ok = False
                break
        checked[key] = bool(ok)
        return ok

    # Assign one patient to a slot. Move an earlier assignment if needed.
    def match(slot, seen):
        for pid, side in choices[slot // 5]:
            if pid in seen or not valid(pid, side):
                continue
            seen.add(pid)
            if pid not in owners or match(owners[pid], seen):
                owners[pid] = slot
                selected[slot] = (pid, side)
                return True
        return False


    for slot in sorted(range(25), key=lambda i: len(choices[i // 5])):
        if not match(slot, set()):
            raise ValueError(
                f"Cannot fill grade {slot // 5} with five distinct patients. "
                f"Four-crop eye counts: {[len(c) for c in choices]}. "
                "Check --val-dir and the crop files in --cache/val."
            )
    return [selected[i] for i in range(25)]


# Load M-Net and A-Net once and return a CPU prediction function.
def predictor(args):
    import torch

    from model import ANet, MNet, frozen_features

    torch.set_num_threads(2)
    m, a = MNet(pretrained=False), ANet()
    # Restore each network from its own checkpoint key and enable evaluation mode.
    for model, p, k in [(m, args.mnet, "model"), (a, args.anet, "anet")]:
        model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)[k])
        model.cpu().eval()

    # Process both eyes together and return results for the requested eye.
    @torch.inference_mode()
    def infer(pair, idx):
        # Convert two RGB arrays to a float batch shaped [1, 2, 3, 492, 492].
        batch = (
            torch.from_numpy(np.stack(pair))
            .permute(0, 3, 1, 2)
            .float()
            .div_(255)
            .unsqueeze(0)
        )
        # Extract features and return M-Net logits, A-Net scores and three map stacks.
        features, logits = frozen_features(m, batch)
        scores, maps = a(features)
        return logits[idx].numpy(), scores[idx].numpy(), [x[idx].numpy() for x in maps]

    return infer


# Draw three rows of maps for one eye, with one column per DR grade.
def plot_maps(path, r, m, a, maps):
    fig, axes = plt.subplots(3, 5, figsize=(14, 8.3), layout="constrained")
    # Compare the true grade with M-Net and combined predictions.
    fig.suptitle(
        f"{r['eye_id']} | True grade {r['grade']} | M-Net {m.argmax()} | M-Net + A-Net {(m + a).argmax()}",
        fontsize=16,
    )
    for i, (name, values) in enumerate(
        zip(["Score map S", "Attention map A", "Gated map G"], maps)
    ):
        
        limit = max(float(np.abs(values).max()), 1e-9)
        # Attention starts at zero. Score and gated maps use a scale centered on zero.
        for j, ax in enumerate(axes[i]):
            im = ax.imshow(
                values[j],
                interpolation="nearest",
                vmin=0 if i == 1 else -limit,
                vmax=limit,
                cmap="viridis" if i == 1 else "RdBu_r",
            )
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(name, fontsize=12)
            if i == 0:
                ax.set_title(f"Grade {j}")
            # Print the gated sum, M-Net logit and their sum beneath each grade.
            if i == 2:
                ax.set_xlabel(
                    f"A-Net sum: {a[j]:+.3f}\nM-Net: {m[j]:+.3f}\nCombined: {m[j] + a[j]:+.3f}",
                    fontsize=10,
                )
        # Add one color bar for the entire row.
        fig.colorbar(im, ax=list(axes[i]), shrink=0.82, pad=0.015)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# Draw cyan outlines around the cached crops on a 1230 by 1230 image.
def overlay(path, base, crops):
    from PIL import ImageDraw

    image = base.copy() if isinstance(base, Image.Image) else Image.fromarray(base)
    image = image.convert("RGB").resize((1230, 1230), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(image)
    for c in crops:
        x, y, u, v = c["box_1230"]
        draw.rectangle((x, y, u - 1, v - 1), outline="#56FFFF", width=4)
    image.save(path, format="PNG")


# Regenerate only the overlays listed in an existing export.
def redraw(args):
    root = args.output
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    patients = read_public(args.cache)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        jobs = []
        for row in rows:
            pid = row["patient_id"]
            eye = row["eye_id"]
            r = patients[pid][eye.rsplit("_", 1)[1]]
            if r["eye_id"] != eye or str(r["grade"]) != row["true_grade"]:
                raise ValueError("Mismatch for " + eye)
            crops = json.loads(row["crop_records"])
            if len(crops) != 4 or crops != r["crops"]:
                raise ValueError("Use the matching crop cache for " + eye)
            folder = root / pid
            target = folder / (eye + "_grade" + row["true_grade"] + "_overlay.png")
            if not target.is_file():
                raise FileNotFoundError(target)
            # Reuse the original image source recorded for this overlay.
            if row["overlay_source"] == "raw":
                raw = locate(r, args.raw_dir, "source")
                if not raw:
                    raise FileNotFoundError(
                        "Set --raw-dir to the raw test folder for " + eye
                    )
                from dataset import crop_black_border

                with Image.open(raw) as f:
                    base = crop_black_border(f.convert("RGB"))
            else:
                path = locate(r, args.val_dir, "cached")
                if not path:
                    raise FileNotFoundError("Set --val-dir for " + eye)
                with Image.open(path) as f:
                    base = f.convert("RGB")
            tmp = Path(temp) / target.name
            overlay(tmp, base, crops)
            jobs.append((tmp, target))
        # Replace the old overlays after all new images have been prepared.
        for tmp, target in jobs:
            tmp.replace(target)
    print(f"Updated {len(jobs)} overlays in {root}. Maps and crops unchanged.")


# Save maps, overlays, original cached JPEGs and an index for the selected eyes.
def export(args, patients, chosen, infer, root):
    rows = []
    for i, (pid, side) in enumerate(chosen, 1):
        pair = patients[pid]
        r = pair[side]
        eye = r["eye_id"]
        idx = int(side == "right")
        # Load both 492 by 492 eyes in left-to-right order for paired inference.
        inputs = []
        for s in ("left", "right"):
            p = locate(pair[s], args.val_dir, "cached")
            with Image.open(p) as im:
                if im.size != (492, 492):
                    raise ValueError(f"Expected 492x492: {p}")
                inputs.append(np.array(im.convert("RGB")))
        # Select one eye's predictions and save its 15 heatmaps.
        m, a, maps = infer(inputs, idx)
        folder = root / pid
        folder.mkdir(exist_ok=True)
        prefix = f"{eye}_grade{r['grade']}"
        plot_maps(folder / (prefix + "_maps.png"), r, m, a, maps)
        # Prefer the raw image for the overlay. Fall back to the prepared image if needed.
        raw = locate(r, args.raw_dir, "source")
        base = inputs[idx]
        if raw:
            from dataset import crop_black_border

            with Image.open(raw) as im:
                base = crop_black_border(im.convert("RGB")).resize(
                    (1230, 1230), Image.Resampling.BILINEAR
                )
        overlay(folder / (prefix + "_overlay.png"), base, r["crops"])
        # Verify each cached patch and copy the JPEG without recompressing it.
        for n, c in enumerate(r["crops"], 1):
            src = args.cache / c["file"]
            with Image.open(src) as im:
                if im.size != (384, 384):
                    raise ValueError(f"Wrong patch dimensions: {src}")
                im.verify()
            shutil.copyfile(src, folder / f"{prefix}_crop_{n}.jpeg")
        # Record the predictions, image source and crop metadata for this eye.
        rows.append(
            [
                pid,
                eye,
                r["grade"],
                int(m.argmax()),
                int((m + a).argmax()),
                "raw" if raw else "prepared_492",
                json.dumps(r["crops"]),
            ]
        )
        print(f"[{i}/{len(chosen)}] Patient {pid}, {side}, grade {r['grade']}", flush=True)
    # Write one index row per exported eye.
    with (root / "index.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "patient_id",
                "eye_id",
                "true_grade",
                "mnet",
                "mnet_plus_anet",
                "overlay_source",
                "crop_records",
            ]
        )
        writer.writerows(rows)


# Rebuild the two learning curves from saved epoch metrics.
def replot(args):
    """Replay loss and kappa using the actual per-epoch record."""
    with args.history.open(encoding="utf-8-sig", newline="") as stream:
        rows = [dict(epoch=int(row["epoch"]), **{
            k: float(row[k]) for k in ("train_loss", "val_loss", "train_qwk", "val_qwk")
        }) for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError("Empty training history")
    # Find the epoch with the highest validation QWK.
    best = max(rows, key=lambda r: r["val_qwk"])["epoch"]
    folder = args.output if args.output != Path("outputs/kaggle_25") else args.history.parent
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "training_curves_replot.png"
    mnet_curves(rows, path, best)
    print(f"Saved {path} from {len(rows)} epochs. Best validation QWK at epoch {best}.")


# Identify four slide rows by matching their original JPEG bytes to the cache.
def match_slide(args, patients):
    """Identify rows by exact JPEG contents. Never infer an ID from grade or appearance."""
    import fitz

    with fitz.open(str(args.match_pdf)) as pdf:
        page = pdf[args.page - 1]
        # Sort the 16 embedded patches by row and then by column.
        panels = sorted(
            (i for i in page.get_image_info(xrefs=True) if i["width"] == i["height"] == 384),
            key=lambda i: (round(i["bbox"][1]), i["bbox"][0]),
        )
        if len(panels) != 16:
            raise ValueError("Expected four rows of four 384-pixel patches. Check --page.")
        hashes = [hashlib.sha256(pdf.extract_image(i["xref"])["image"]).hexdigest() for i in panels]
    # Group the hashes into four ordered sets of four crops.
    targets = [tuple(hashes[j:j+4]) for j in range(0,16,4)]
    matches = {key: [] for key in targets}
    first = {key[0] for key in targets}
    # Compare the first crop before hashing the other three files.
    for pair in patients.values():
        for r in pair.values():
            files = [args.cache / c["file"] for c in r["crops"]]
            if len(files) != 4 or not files[0].is_file():
                continue
            h = digest(files[0])
            if h in first and all(p.is_file() for p in files):
                key = (h, *(digest(p) for p in files[1:]))
                if key in matches:
                    matches[key].append(r["eye_id"])
    if any(len(matches[key]) != 1 for key in targets):
        raise ValueError("No unique exact match for every row. Use the original cache and PDF or specify --eyes.")
    return [matches[key][0] for key in targets]


# Parse the visualization options and route the selected task.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, value in {
        "cache": "outputs/cnet_kaggle_cache",
        "val-dir": "val_492",
        "raw-dir": "test",
        "mnet": "outputs/mnet_10k_gamma03/best_mnet.pt",
        "anet": "outputs/anet_from_mnet_10k_gamma03/best_anet.pt",
        "output": "outputs/kaggle_25",
    }.items():
        p.add_argument("--" + key, type=Path, default=Path(value))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--redraw",
        action="store_true",
        help="Replace only the existing overlay PNGs in --output",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--eyes", nargs="+", help="Exact IDs, e.g. 34218_left")
    mode.add_argument("--history", type=Path, help="Redraw M-Net loss and QWK from history.csv")
    mode.add_argument("--match-pdf", type=Path, help="Match the four rows of a slide to validation JPEGs")
    p.add_argument("--page", type=int, default=17)
    args = p.parse_args()
    # Handle curve plotting and overlay-only updates before loading any models.
    if args.redraw and (args.history or args.match_pdf or args.eyes):
        p.error("Use --redraw alone with an existing export")
    if args.history:
        return replot(args)
    if args.redraw:
        return redraw(args)
    # Verify the official split and the checkpoints used to generate the crop cache.
    settings = json.loads((args.cache / "settings.json").read_text(encoding="utf8"))
    if settings.get("split") != "eyepacs_kaggle_train_public":
        p.error("Expected official Kaggle cache.")
    for key in ["mnet", "anet"]:
        if digest(getattr(args, key)) != settings[key + "_sha256"]:
            p.error(key + " checkpoint does not match the chosen crop cache.")
    patients = read_public(args.cache)
    if args.match_pdf:
        args.eyes = match_slide(args, patients)
    # Use requested or PDF-matched eye IDs, otherwise select 25 cases.
    if args.eyes:
        chosen = []
        for eye in dict.fromkeys(args.eyes):
            pid, side = eye.rsplit("_",1)
            if side not in ("left","right") or set(patients.get(pid,{})) != {"left","right"}:
                p.error(f"Missing validation pair for {eye} in {args.cache}")
            chosen.append((pid,side))
    else:
        chosen = select(patients, args)
    print(
        "CPU only | Public validation | retina mask:",
        settings.get("retina_mask"),
        flush=True,
    )
    # Load the networks and choose an unused output folder.
    infer = predictor(args)
    out = args.output
    n = 1
    while out.exists():
        n += 1
        out = args.output.with_name(args.output.name + f"_{n}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build the export in a temporary directory before moving it into place.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        export(args, patients, chosen, infer, stage)
        stage.rename(out)
    print("Saved eye visualizations and index.csv in", out.resolve())


# Run the command-line workflow only when this file is executed directly.
if __name__ == "__main__":
    main()
