"""T-18: cost table for all methods, measured on ONE machine (run it on the DGX).

What it measures (CPU, nothing on the test set, no preds file written):
  preprocess_ms      common/preprocess.py, raw APTOS png -> 600x600, one core       (all methods)
  handcrafted_ms     classical/handcrafted.extract on the preprocessed image, one core (svm_hc, rf_hc)
  per regressor      tuning_s  = fit + val predict of every grid config (same grid as run.py)
                     refit_s   = fit of the selected config on train (median of --repeats)
                     predict_batch_ms = predict all val+test rows / n rows
                     predict_one_ms   = predict one row at a time (like one patient)
What it reads (already measured on the DGX by deep/cost.py and deep/features.py):
  reports/cost.json  B7 fine-tune: train hours, batch-1 ms (score head) and feature ms (frozen Stage-1)

Usage from the repo root (labels and image dir in local_paths.json, like run.py):
  python classical/cost.py --cnn features/cnn_eyepacs.npy --hc features/handcrafted.npy
  python classical/cost.py --cnn features/cnn_eyepacs.npy --n-images 0     # skip image timings
Writes reports/T18_cost.csv, reports/T18_cost.md, reports/T18_cost_env.json (no labels, no paths).
"""
import argparse
import json
import os
import platform
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "classical"))

from common.io import image_path  # noqa: E402
from common.preprocess import preprocess_path  # noqa: E402
from run import PARAM_GRIDS, load_data, make_model, rmse  # noqa: E402

# method -> (regressor, which feature file)
METHODS = {"svm": ("svm", "cnn"), "rf": ("rf", "cnn"), "svm_hc": ("svm", "hc"), "rf_hc": ("rf", "hc")}


def median_ms(fn, items, warm):
    """Run fn on each item, drop the first `warm`, return median ms per call."""
    times = []
    for k, item in enumerate(items):
        t0 = time.perf_counter()
        fn(item)
        if k >= warm:
            times.append(1000 * (time.perf_counter() - t0))
    return round(st.median(times), 2), len(times)


def image_timings(image_ids, warm, with_handcrafted):
    """Preprocessing and hand-crafted extraction, one core, same images."""
    cv2.setNumThreads(1)
    pre_ms, n = median_ms(lambda i: preprocess_path(image_path(i)), image_ids, warm)
    out = {"preprocess_ms": pre_ms, "n_images_timed": n}
    if with_handcrafted:
        from handcrafted import extract
        imgs = [preprocess_path(image_path(i)) for i in image_ids]   # preprocessing not counted here
        out["handcrafted_ms"], _ = median_ms(extract, imgs, warm)
    return out


def regressor_timings(model_name, X, y, is_train, is_val, is_eval, repeats, warm, n_one):
    scaler = StandardScaler().fit(X[is_train])
    Xtr, Xva, Xev = scaler.transform(X[is_train]), scaler.transform(X[is_val]), scaler.transform(X[is_eval])
    ytr, yva = y[is_train], y[is_val]

    # same grid and selection rule as run.py; the selected config must match the official run
    configs = list(ParameterGrid(PARAM_GRIDS[model_name]))
    t0 = time.perf_counter()
    val_rmse = []
    for p in configs:
        m = make_model(model_name, p).fit(Xtr, ytr)
        val_rmse.append(rmse(yva, m.predict(Xva)))
    tuning_s = time.perf_counter() - t0
    best = configs[int(np.argmin(val_rmse))]

    refit, batch = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model = make_model(model_name, best).fit(Xtr, ytr)
        refit.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        model.predict(Xev)
        batch.append(1000 * (time.perf_counter() - t0) / len(Xev))
    one_ms, _ = median_ms(lambda r: model.predict(r), [Xev[i:i + 1] for i in range(warm + n_one)], warm)
    return {"selected": json.dumps(best), "best_val_rmse": round(min(val_rmse), 4),
            "n_configs": len(configs), "tuning_s": round(tuning_s, 1),
            "refit_s": round(st.median(refit), 2), "predict_batch_ms": round(st.median(batch), 4),
            "predict_one_ms": one_ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", required=True, help="features/cnn_eyepacs.npy")
    ap.add_argument("--hc", help="features/handcrafted.npy (rows for svm_hc, rf_hc are skipped without it)")
    ap.add_argument("--deep-cost", default=str(REPO / "reports" / "cost.json"))
    ap.add_argument("--n-images", type=int, default=200, help="val images to time (0 = skip)")
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(REPO / "reports"))
    args = ap.parse_args()

    deep = json.loads(Path(args.deep_cost).read_text())
    try:  # the CPU numbers must come from the machine that measured reports/cost.json
        import torch
        here = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    except ImportError:
        here = "no torch"
    if here != deep.get("machine"):
        print(f"WARNING: this machine ({here}) is not the one in {args.deep_cost} ({deep.get('machine')}); "
              "run on the DGX so every number comes from one machine", flush=True)
    feats = {"cnn": args.cnn, "hc": args.hc}
    data = {k: load_data(p) for k, p in feats.items() if p}
    ids, y, is_train, is_val, is_eval = data["cnn"][0], *data["cnn"][2:]
    n_fit = int((is_train | is_val).sum())   # images whose features must exist before tuning

    img = {}
    if args.n_images:
        val_ids = ids.loc[is_val, "image_id"].tolist()[:args.warm + args.n_images]
        img = image_timings(val_ids, args.warm, with_handcrafted=bool(args.hc))
        print("images:", img, flush=True)

    # per-image feature cost of each branch (ms), and whether it needs a GPU
    b7_feat_ms = deep["infer_batch1_feature"]["end_to_end_ms"]["median"]
    feat_ms = {"cnn": b7_feat_ms, "hc": img.get("handcrafted_ms", np.nan)}
    pre_ms = img.get("preprocess_ms", np.nan)

    rows = []
    for method, (model_name, fk) in METHODS.items():
        if fk not in data:
            print(f"skip {method}: no --{fk} features")
            continue
        _, X, *_ = data[fk]
        print(f"timing {method} on {X.shape[1]} features ...", flush=True)
        r = regressor_timings(model_name, X, y, is_train, is_val, is_eval, args.repeats, args.warm, 200)
        train_s = n_fit * feat_ms[fk] / 1000 + r["tuning_s"] + r["refit_s"]
        rows.append({"method": method, "features": "B7 Stage-1 frozen (GPU)" if fk == "cnn" else "hand-crafted (CPU)",
                     "needs_gpu": fk == "cnn", **r,
                     "feature_ms": feat_ms[fk], "preprocess_ms": pre_ms,
                     "train_total_h": round(train_s / 3600, 3),
                     "infer_ms_per_image": round(pre_ms + feat_ms[fk] + r["predict_one_ms"], 1)})

    rows.append({"method": "b7_finetune", "features": "B7 + CBAM fine-tuned end to end (GPU)", "needs_gpu": True,
                 "feature_ms": deep["infer_batch1_score"]["end_to_end_ms"]["median"], "preprocess_ms": pre_ms,
                 "train_total_h": deep["train_total_h"],
                 "infer_ms_per_image": round(pre_ms + deep["infer_batch1_score"]["end_to_end_ms"]["median"], 1)})
    table = pd.DataFrame(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "T18_cost.csv", index=False)
    show = table[["method", "needs_gpu", "train_total_h", "tuning_s", "refit_s",
                  "feature_ms", "predict_one_ms", "infer_ms_per_image"]]
    note = (f"\nSame machine for every number (GPU {deep.get('machine')}, "
            f"{os.cpu_count()} CPU cores). train_total_h = feature extraction for the {n_fit} train+val images "
            f"+ grid tuning + refit (B7: logged training wall-clock, {deep['train_epochs']} epochs). "
            f"infer_ms_per_image = preprocessing + features or network + regressor, one image at a time. "
            f"Stage-1 EyePACS pretraining is an upstream cost shared by svm, rf and b7_finetune, not counted.\n")
    md = ["| " + " | ".join(show.columns) + " |", "|" + "---|" * len(show.columns)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in show.itertuples(index=False)]
    (out / "T18_cost.md").write_text("# T-18 cost (one machine)\n\n" + "\n".join(md) + "\n" + note)
    (out / "T18_cost_env.json").write_text(json.dumps({
        "measured_vn": time.strftime("%F %H:%M", time.gmtime(time.time() + 7 * 3600)),
        "gpu": deep.get("machine"), "cpu_count": os.cpu_count(), "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
        "opencv": cv2.__version__, "image_timings": img, "deep_cost_measured_vn": deep.get("measured_vn"),
        "warm": args.warm, "repeats": args.repeats}, indent=1))
    print(show.to_string(index=False))
    print("wrote", out / "T18_cost.csv", out / "T18_cost.md")


if __name__ == "__main__":
    main()
