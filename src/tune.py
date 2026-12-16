import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC


GRID = list(
    itertools.product(
        [1.0, 0.1, 10.0, 100.0],
        ["scale", 0.01, 0.1, 0.2, 1.0, 10.0]
    )
)

COLS = ["p" + str(i) for i in range(5)]


# Raise an error if a validation condition fails.
def check(ok, msg):
    if not ok:
        raise ValueError(msg)


# Load cached five-dimensional probability features and validate the dataset.
def load(path, n, limit):
    df = pd.read_csv(path)

    x = df[COLS].to_numpy(float)

    check(
        len(df) == n
        and df.image.nunique() == n
        and df.grade.isin(range(limit)).all(),
        f"Unexpected rows or grades in {path}",
    )

    check(
        np.isfinite(x).all()
        and (x >= 0).all()
        and np.allclose(x.sum(1), 1, atol=1e-5),
        f"Invalid probabilities in {path}",
    )

    return df, x


# Generate stratified cross-validation folds while keeping related images together.
def folds(y, g, n):
    return list(
        StratifiedGroupKFold(
            n_splits=n,
            shuffle=True,
            random_state=42
        ).split(
            np.zeros(len(y)),
            y,
            g
        )
    )


# Initialize an RBF-SVM with the specified C and gamma values.
def model(param):
    return SVC(
        C=param[0],
        gamma=param[1],
        kernel="rbf",
        cache_size=192
    )


THRESHOLDS = None


# Find the decision threshold that maximizes validation accuracy.
def cutoff(y, s, grid=None):
    order = np.argsort(s)

    a = s[order]

    candidates = (
        np.unique(
            np.r_[a, 0.0, np.nextafter(a[-1], np.inf)]
        )
        if grid is None
        else np.unique(np.asarray(grid, float))
    )

    check(
        len(candidates) > 0 and np.isfinite(candidates).all(),
        "Invalid thresholds"
    )

    i = np.searchsorted(
        a,
        candidates,
        side="left"
    )

    correct = (
        y.sum()
        + i
        - 2 * np.r_[0, np.cumsum(y[order])][i]
    )

    best = np.flatnonzero(correct == correct.max())

    j = best[np.argmin(abs(candidates[best]))]

    return (
        float(candidates[j]),
        float(correct[j] / len(y)),
        len(candidates)
    )


# Evaluate one SVM hyperparameter combination and optimize its decision threshold.
def candidate(p, x, y, splits):
    scores = np.full(len(y), np.nan)

    auc = []

    for tr, va in splits:
        scores[va] = model(p).fit(
            x[tr],
            y[tr]
        ).decision_function(x[va])

        auc.append(
            roc_auc_score(y[va], scores[va])
        )

    check(
        np.isfinite(scores).all(),
        "Incomplete validation"
    )

    threshold, acc, n = cutoff(
        y,
        scores,
        THRESHOLDS
    )

    return dict(
        C=p[0],
        gamma=p[1],
        threshold=threshold,
        validation_accuracy=acc,
        validation_auc=np.mean(auc),
        thresholds_tested=n,
    )


# Perform parallel grid search over 24 SVM combinations and select the best configuration.
def search(x, y, g, n, path, args):
    splits = folds(y, g, n)

    for tr, va in splits:
        check(
            not set(g[tr]).intersection(g[va]),
            "Group leakage"
        )

    keys = [
        "validation_accuracy",
        "validation_auc"
    ]

    if args.metric == "auc":
        keys.reverse()

    rows = []

    for start in range(0, len(GRID), args.jobs):
        rows.extend(
            Parallel(
                n_jobs=args.jobs,
                prefer="threads"
            )(
                delayed(candidate)(p, x, y, splits)
                for p in GRID[start : start + args.jobs]
            )
        )

        ranked = pd.DataFrame(rows).sort_values(
            keys,
            ascending=False,
            kind="stable"
        )

        ranked.to_csv(path, index=False)

        print(
            path.stem,
            len(rows),
            "of",
            len(GRID),
            flush=True
        )

    best = ranked.iloc[0]

    print(
        "C", best.C,
        "gamma", best.gamma,
        "threshold", best.threshold,
        flush=True
    )

    return (best.C, best.gamma), best.threshold


# Calculate AUC, accuracy, sensitivity, specificity and positive prediction counts.
def metrics(y, s, t):
    f, r, _ = roc_curve(
        y,
        s,
        drop_intermediate=False
    )

    pred = s >= t

    return dict(
        auc=roc_auc_score(y, s),
        accuracy=accuracy_score(y, pred),
        sensitivity=pred[y == 1].mean(),
        specificity=(~pred[y == 0]).mean(),
        sensitivity_at_specificity_50=np.interp(0.5, f, r),
        positive_predictions=int(pred.sum()),
    )


# Save image-level predictions and compare baseline and optimized SVM performance.
def report(out, task, df, y, b, s, t, fold):
    df[["image", "grade"]].assign(
        target=y,
        fold=fold,
        baseline_score=b,
        score=s,
        threshold=t,
        prediction=(s >= t).astype(int),
    ).to_csv(
        out / (task + "_predictions.csv"),
        index=False
    )

    result = []

    for name, score, threshold in [
        ("baseline", b, 0),
        ("optimized", s, t)
    ]:
        row = dict(
            task=task,
            method=name,
            **metrics(y, score, threshold)
        )

        print(row, flush=True)

        result.append(row)

    return result


# Evaluate referable DR using outer 10-fold and inner 5-fold grouped cross-validation.
def referable(a, out, df, x):
    meta = (
        pd.read_csv(
            a.root / "referable" / "predictions.csv"
        )
        .set_index("image", verify_integrity=True)
        .loc[df.image]
    )

    check(
        (meta.grade.to_numpy() == df.grade.to_numpy()).all(),
        "Grade mismatch"
    )

    y = (df.grade.to_numpy() >= 2).astype(int)

    g = meta.group.to_numpy()

    f = meta.fold.to_numpy()

    check(
        not meta.group.isna().any()
        and set(f) == set(range(1, 11)),
        "Missing groups or folds",
    )

    s = np.zeros(len(y))

    t = np.zeros(len(y))

    selected = []

    for k in range(1, 11):
        tr, te = f != k, f == k

        check(
            not set(g[tr]).intersection(g[te]),
            "Duplicate across outer folds"
        )

        p, th = search(
            x[tr],
            y[tr],
            g[tr],
            5,
            out / f"inner_{k:02}.csv",
            a
        )

        fit = model(p).fit(
            x[tr],
            y[tr]
        )

        s[te] = fit.decision_function(x[te])

        t[te] = th

        selected.append(
            dict(
                fold=k,
                C=p[0],
                gamma=p[1],
                threshold=th,
                effective_gamma=fit._gamma,
                **metrics(y[te], s[te], th),
            )
        )

    pd.DataFrame(selected).to_csv(
        out / "referable_outer_folds.csv",
        index=False
    )

    rows = report(
        out,
        "referable",
        df,
        y,
        meta.score.to_numpy(),
        s,
        t,
        f
    )

    search(
        x,
        y,
        g,
        5,
        out / "referable_future_grid.csv",
        a
    )

    return rows


# Tune the SVM using patient-grouped EyePACS folds and evaluate normal vs abnormal on Messidor.
def normal(a, out, df, x):
    e, z = load(
        a.root / "eyepacs_features.csv",
        35126,
        5
    )

    ids = e.image.str.extract(
        r"^(.+)_(left|right)$"
    )

    check(
        not ids.isna().any().any()
        and ids[0].value_counts().eq(2).all(),
        "Expected paired EyePACS IDs",
    )

    g = ids[0].to_numpy()

    y = (e.grade.to_numpy() > 0).astype(int)

    p, t = search(
        z,
        y,
        g,
        a.eye_folds,
        out / "normal_eyepacs_grid.csv",
        a
    )

    fit = model(p).fit(z, y)

    s = fit.decision_function(x)

    b = model(
        (1.0, "scale")
    ).fit(z, y).decision_function(x)

    return report(
        out,
        "normal",
        df,
        (df.grade.to_numpy() > 0).astype(int),
        b,
        s,
        t,
        0
    )


# Configure grid search, run the selected classification tasks and save comparison results.
def main():
    parser = argparse.ArgumentParser(
        description="Joint RBF-SVM and threshold selection on cached features"
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/messidor")
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        choices=range(1, 9)
    )

    parser.add_argument(
        "--eye-folds",
        type=int,
        default=3,
        choices=[3, 5]
    )

    parser.add_argument(
        "--metric",
        choices=["accuracy", "auc"],
        default="accuracy"
    )

    parser.add_argument(
        "--mode",
        choices=["all", "referable", "normal"],
        default="all"
    )

    a = parser.parse_args()

    df, x = load(
        a.root / "messidor_features.csv",
        1200,
        4
    )

    out = (
        a.root
        / "joint_grid"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    out.mkdir(parents=True)

    print("Saving to", out.resolve(), flush=True)

    (out / "settings.txt").write_text(
        f"{a}\nGrid={GRID}\n"
        f"Thresholds={THRESHOLDS} (None=all validation score boundaries)\n"
    )

    rows = []

    for fn in (referable, normal):
        if a.mode in ("all", fn.__name__):
            rows.extend(fn(a, out, df, x))

            pd.DataFrame(rows).to_csv(
                out / "comparison.csv",
                index=False
            )

    print("Finished:", out.resolve())


if __name__ == "__main__":
    main()