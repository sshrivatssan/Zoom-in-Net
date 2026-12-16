import argparse
import hashlib
import json
import sqlite3
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from crops import HIGH, MAX_CROPS, PATCH, WHOLE, crop_black_border, sha256
from model import ANet, MNet
from utils import image_tensor, joint, load_file, load_weights, patches_from_maps, score


COLS = ["p0", "p1", "p2", "p3", "p4"]

FIX = {
    "20051020_63045_0100_pp": 0,
    "20051020_64007_0100_pp": 3,
    "20051020_63936_0100_pp": 1,
    "20060523_48477_0100_pp": 3,
}

DUPS = """02_55582 02_54744
02_41076 02_40508
02_48287 02_41238
02_48586 02_41260
02_55457 02_54530
02_55626 05_33025
02_54783 02_55607
02_48575 02_41034
05_32966 05_35099
02_55484 02_54555
05_32981 05_35110
02_55562 02_54611
02_54547 02_55498"""

groups = {}

for line in DUPS.splitlines():
    u, v = ["200512" + k + "_0400_pp" for k in line.split()]
    groups[u] = groups[v] = u


# Raise an error if a validation check fails.
def require(ok, msg):
    if not ok:
        raise ValueError(msg)


# Collect image paths using their filenames as unique identifiers.
def index(root, suffixes):
    result = {}

    for p in root.rglob("*"):
        if p.suffix.lower() in suffixes and p.is_file():
            k = p.stem.lower()
            require(k not in result, f"Duplicate filename: {p}")
            result[k] = p

    return result


# Validate the DR grade and convert it into an integer.
def grade(x, limit):
    n = float(x)

    require(
        n.is_integer() and 0 <= n <= limit,
        f"Invalid grade {x}"
    )

    return int(n)


# Load Messidor images and annotations, group duplicate images and save the manifest.
def mess(a):
    images = index(a.messidor, {".tif", ".tiff"})

    books = sorted(
        p
        for p in a.messidor.rglob("*")
        if p.suffix.lower() in (".xls", ".xlsx")
        and not p.name.startswith("~$")
    )

    require(
        len(books) == 12 and len(images) == 1200,
        f"Found {len(books)} workbooks, {len(images)} TIFFs",
    )

    data = {}

    for book in books:
        df = pd.read_excel(book).dropna(how="all")

        df.columns = [
            " ".join(str(c).lower().split())
            for c in df.columns
        ]

        require(len(df) == 100, f"{book}: {len(df)} rows")

        for name, g in zip(df["image name"], df["retinopathy grade"]):
            k = Path(str(name).strip()).stem.lower()

            require(
                k in images and k not in data,
                f"Missing or repeated image: {name}"
            )

            raw = grade(g, 3)

            data[k] = (
                images[k],
                FIX.get(k, raw) if a.correct_grades else raw,
                raw,
                groups.get(k, k),
            )

    require(
        set(images) == set(data),
        "TIFF/annotation mismatch"
    )

    require(
        set(groups) <= set(data),
        "Unexpected Base33 filenames. Check duplicate list."
    )

    rows = [data[k] for k in sorted(data)]

    manifest = pd.DataFrame(
        rows,
        columns=["path", "grade", "original_grade", "group"]
    )

    manifest.to_csv(a.out / "manifest.csv", index=False)

    print(
        "Messidor: 1200 matched images. Grade counts:",
        manifest.grade.value_counts().sort_index().to_dict(),
    )

    print(
        "13 documented pairs grouped. Labels changed:",
        sum(manifest.grade != manifest.original_grade),
    )

    return [[(p, y)] for p, y, _, _ in rows], manifest.group.to_numpy()


# Load EyePACS images and pair the left and right eyes of each patient.
def eyes(a):
    images = index(a.train, {".jpg", ".jpeg", ".png"})

    df = pd.read_csv(a.labels)

    data = {}

    for name, g in zip(df["image"], df["level"]):
        k = Path(str(name).strip()).stem.lower()

        require(
            k in images and k not in data,
            f"Check original EyePACS training image: {name}",
        )

        data[k] = (images[k], grade(g, 4))

    ids = sorted({k.rsplit("_", 1)[0] for k in data})

    require(
        len(ids) == 17563 and len(data) == 35126,
        "Expected 35,126 EyePACS training labels",
    )

    return [
        [data[k + "_left"], data[k + "_right"]]
        for k in ids
    ]


# Remove black borders and prepare 492 × 492 and 1230 × 1230 images.
def prepare(pair):
    whole, high = [], []

    for path, _ in pair:
        with Image.open(path) as img:
            im = crop_black_border(img.convert("RGB"))

        whole.append(
            image_tensor(
                im.resize(
                    (WHOLE, WHOLE),
                    Image.Resampling.BILINEAR
                )
            )
        )

        high.append(
            im.resize(
                (HIGH, HIGH),
                Image.Resampling.BILINEAR
            )
        )

    return torch.stack(whole).unsqueeze(0), high


# Prepare upcoming images in parallel using multiple CPU threads.
def prefetch(pairs, workers):
    it = iter(pairs)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque(
            pool.submit(prepare, next(it))
            for _ in range(min(len(pairs), workers + 1))
        )

        while queue:
            result = queue.popleft().result()

            pair = next(it, None)

            if pair is not None:
                queue.append(pool.submit(prepare, pair))

            yield result


# Perform self-pairing, extract crops and combine M-Net, A-Net and C-Net scores.
def infer(models, whole, high):
    m, a, joint_models, settings, dev = models

    single = len(high) == 1

    if single:
        whole = whole.repeat(1, 2, 1, 1, 1)

    x = whole.to(dev).float() / 255.0

    with torch.inference_mode():
        maps, _ = m.extract_features(x)

        _, (_, _, g) = a(maps.flatten(0, 1))

        crops = patches_from_maps(
            g.cpu(),
            high,
            settings,
            resized=True
        )

        p = torch.zeros(
            (2, MAX_CROPS, 3, PATCH, PATCH),
            dtype=torch.uint8
        )

        v = torch.zeros(
            (2, MAX_CROPS),
            dtype=torch.bool
        )

        for eye in range(len(high)):
            for slot in range(MAX_CROPS):
                key = f"crop_{eye}_{slot}"

                if key in crops:
                    with Image.open(BytesIO(crops[key].tobytes())) as im:
                        p[eye, slot] = image_tensor(im.convert("RGB"))

                    v[eye, slot] = True

        if single:
            p[1] = p[0]
            v[1] = v[0]

        z, y, c = score(
            joint_models,
            x,
            p.to(dev),
            v.to(dev)
        )

        return (
            (z + y + c)
            .softmax(-1)[: len(high)]
            .cpu()
            .numpy()
            .tolist()
        )


# Verify checkpoint consistency and load the trained models for inference.
def models(a):
    dev = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", dev, flush=True)

    ck = load_file(a.joint)

    settings = ck["cache_settings"]

    require(
        ck.get("anet_scale", 1) == 1,
        "Expected equal-weight joint model"
    )

    require(
        settings["mnet_sha256"] == sha256(a.mnet)
        and settings["anet_sha256"] == sha256(a.anet),
        "Crop proposal checkpoint mismatch",
    )

    return (
        load_weights(
            MNet(pretrained=False),
            load_file(a.mnet)["model"],
            dev
        ),
        load_weights(
            ANet(),
            load_file(a.anet)["anet"],
            dev
        ),
        joint(ck, dev),
        settings,
        dev,
    )


# Extract five-dimensional softmax features, cache them in SQLite and export to CSV.
def features(a, name, pairs, net):
    keys = []

    for pair in pairs:
        files = [
            (
                str(p.resolve()),
                p.stat().st_size,
                p.stat().st_mtime_ns
            )
            for p, _ in pair
        ]

        keys.append(
            hashlib.sha256(
                json.dumps([a.fingerprint, files]).encode()
            ).hexdigest()
        )

    db = sqlite3.connect(a.out / "features.sqlite")

    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS features "
            "(id TEXT PRIMARY KEY, probs TEXT)"
        )

        cached = dict(
            db.execute("SELECT id,probs FROM features")
        )

        todo = [
            i for i, k in enumerate(keys)
            if k not in cached
        ]

        print(
            name,
            "cached:",
            len(pairs) - len(todo),
            "remaining:",
            len(todo),
            flush=True
        )

        if todo and not net:
            net.append(models(a))

        start = time.monotonic()

        for n, (i, (whole, high)) in enumerate(
            zip(
                todo,
                prefetch([pairs[i] for i in todo], a.workers)
            ),
            1
        ):
            probs = infer(net[0], whole, high)

            val = json.dumps(probs, allow_nan=False)

            db.execute(
                "INSERT OR REPLACE INTO features VALUES (?,?)",
                (keys[i], val)
            )

            cached[keys[i]] = val

            if n % 10 == 0:
                db.commit()

            if n in (1, 10, len(todo)) or n % 100 == 0:
                print(
                    f"{name} {n}/{len(todo)} | "
                    f"ETA {(time.monotonic() - start) * (len(todo) - n) / n / 60:.1f} min",
                    flush=True,
                )

    finally:
        db.commit()
        db.close()

    rows = []

    for k, pair in zip(keys, pairs):
        vals = json.loads(cached[k])

        require(
            len(vals) == len(pair),
            "Cache length mismatch"
        )

        for (p, y), vec in zip(pair, vals):
            require(
                len(vec) == 5
                and np.isclose(sum(vec), 1)
                and min(vec) >= 0,
                "Bad probability vector",
            )

            rows.append([p.stem, y] + vec)

    df = pd.DataFrame(
        rows,
        columns=["image", "grade"] + COLS
    )

    df.to_csv(
        a.out / (name + "_features.csv"),
        index=False
    )

    return df


# Calculate AUC, accuracy and sensitivity at 50% specificity.
def metrics(y, s):
    from sklearn.metrics import (
        accuracy_score,
        roc_auc_score,
        roc_curve
    )

    f, t, _ = roc_curve(
        y,
        s,
        drop_intermediate=False
    )

    return dict(
        auc=roc_auc_score(y, s),
        accuracy=accuracy_score(y, s >= 0),
        sensitivity_at_specificity_50=float(
            np.interp(0.5, f, t)
        ),
    )


# Evaluate the RBF SVM using grouped Messidor cross-validation or EyePACS training.
def evaluate(a, m, group, e=None):
    import matplotlib
    from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.svm import SVC

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    task = "referable" if e is None else "normal_abnormal"

    folder = a.out / task
    folder.mkdir(exist_ok=True)

    x = m[COLS].to_numpy()

    y = (
        m.grade.to_numpy() >= (2 if e is None else 1)
    ).astype(int)

    fold = np.zeros(len(y), int)

    s = np.full(len(y), np.nan)

    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )

    if e is None:
        stats = []

        cv = StratifiedGroupKFold(
            n_splits=10,
            shuffle=True,
            random_state=42
        )

        for j, (tr, te) in enumerate(cv.split(x, y, group), 1):
            require(
                not set(group[tr]).intersection(group[te]),
                "Duplicate leakage"
            )

            s[te] = svm.fit(
                x[tr],
                y[tr]
            ).decision_function(x[te])

            fold[te] = j

            stats.append(
                dict(
                    fold=j,
                    train=len(tr),
                    test=len(te),
                    **metrics(y[te], s[te])
                )
            )

        pd.DataFrame(stats).to_csv(
            folder / "fold_results.csv",
            index=False
        )

    else:
        s = svm.fit(
            e[COLS].to_numpy(),
            (e.grade.to_numpy() > 0).astype(int)
        ).decision_function(x)

    require(
        np.isfinite(s).all(),
        "Missing decision scores"
    )

    pred = (s >= 0).astype(int)

    m[["image", "grade"]].assign(
        target=y,
        score=s,
        prediction=pred,
        fold=fold,
        group=group
    ).to_csv(
        folder / "predictions.csv",
        index=False
    )

    result = dict(
        task=task,
        **metrics(y, s)
    )

    print(result)

    labels = (
        ["Non-referable", "Referable"]
        if e is None
        else ["Normal", "Abnormal"]
    )

    disp = ConfusionMatrixDisplay.from_predictions(
        y,
        pred,
        display_labels=labels,
        cmap="Blues",
        colorbar=False
    )

    disp.figure_.savefig(
        folder / "confusion_matrix.png",
        dpi=220,
        bbox_inches="tight"
    )

    plt.close(disp.figure_)

    f, t, _ = roc_curve(y, s)

    curve = (
        "Referable DR" if e is None else "Abnormal vs. normal",
        f,
        t,
        result["auc"],
    )

    plot([curve], folder / "roc_curve.png")

    return result, curve


# Plot and save individual or combined ROC curves with their AUC values.
def plot(curves, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="0.65"
    )

    for label, f, t, auc in curves:
        ax.plot(
            f,
            t,
            lw=2,
            label=f"{label} (AUC {auc:.3f})"
        )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1.01),
        xlabel="False positive rate",
        ylabel="True positive rate",
    )

    ax.legend(
        loc="lower right",
        fontsize=9
    )

    fig.tight_layout()

    fig.savefig(path, dpi=250)

    plt.close(fig)


# Configure experiment settings, extract features and run Messidor evaluation.
def main():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--mode",
        choices=["check", "referable", "normal", "all"],
        default="check"
    )

    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, 9),
        default=4
    )

    p.add_argument(
        "--correct-grades",
        action="store_true"
    )

    for k, v in dict(
        messidor=r"Messidor",
        train="train",
        labels="trainLabels.csv",
        out="outputs/messidor",
        mnet="outputs/mnet_10k_gamma03/best_mnet.pt",
        anet="outputs/anet_from_mnet_10k_gamma03/best_anet.pt",
        joint="outputs/joint_kaggle_fresh_direct_w4/best_joint.pt",
    ).items():
        p.add_argument(
            "--" + k,
            type=Path,
            default=Path(v)
        )

    a = p.parse_args()

    if a.labels.is_dir():
        a.labels = a.labels / "trainLabels.csv"

    if a.correct_grades:
        a.out = a.out / "corrected"

    a.out.mkdir(
        exist_ok=True,
        parents=True
    )

    pairs, group = mess(a)

    if a.mode == "check":
        print("Manifest:", a.out / "manifest.csv")
        return

    a.fingerprint = [
        "v1-selfpair",
        sha256(a.mnet),
        sha256(a.anet),
        sha256(a.joint)
    ]

    net = []
    results = []
    curves = []

    m = features(a, "messidor", pairs, net)

    for task in ["referable", "normal"] if a.mode == "all" else [a.mode]:
        e = (
            features(a, "eyepacs", eyes(a), net)
            if task == "normal"
            else None
        )

        row, curve = evaluate(a, m, group, e)

        results.append(row)
        curves.append(curve)

        pd.DataFrame(results).to_csv(
            a.out / (
                "final_results.csv"
                if a.mode == "all"
                else task + "_results.csv"
            ),
            index=False,
        )

    if len(curves) == 2:
        plot(curves, a.out / "combined_roc.png")

    print("Saved:", a.out.resolve())


if __name__ == "__main__":
    main()