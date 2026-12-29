#!/usr/bin/env python3
"""So sánh công bằng 4 model trên 2 bản dữ liệu toàn quốc (dedupe 250 m và 100 m).
Cùng cách chia cho cả hai bản: mỗi khối 10 km được băm (theo seed) vào train 70% / val 15% / test 15%, lặp N_SEEDS lần.
Mỗi lần: chọn tham số trên VAL, fit lại trên TRAIN+VAL, chấm TEST một lần.
Chạy:  PYTHONPATH=scripts .venv/bin/python scripts/compare_100_250.py   ->  data_vn/national/compare_100_250.csv
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from train_3way import META, families, grid

warnings.filterwarnings("ignore")
N_SEEDS = 10
DATA = {"250 m": "data_vn/national/dataset.csv", "100 m": "data_vn/national/r100.csv"}


def side(block: str, seed: int) -> str:
    h = int(hashlib.md5(f"{seed}|{block}".encode()).hexdigest()[:8], 16) / 16 ** 8
    return "train" if h < 0.70 else ("val" if h < 0.85 else "test")


def main() -> None:
    rows = []
    for dname, path in DATA.items():
        ds = pd.read_csv(path)
        cols = [c for c in ds.columns if c not in META]
        for seed in range(N_SEEDS):
            s = ds["block10k"].map(lambda b: side(b, seed))
            tr, va, te = ds[s == "train"], ds[s == "val"], ds[s == "test"]
            trva = pd.concat([tr, va])
            for name, (build, space) in families().items():
                best = (-1.0, None)
                for params in grid(space):
                    auc = roc_auc_score(va["label"], build(**params).fit(tr[cols], tr["label"]).predict_proba(va[cols])[:, 1])
                    if auc > best[0]: best = (auc, params)
                final = build(**best[1]).fit(trva[cols], trva["label"])
                p = final.predict_proba(te[cols])[:, 1]
                rows.append(dict(data=dname, seed=seed, model=name, n_pos=int(ds["label"].sum()), n_test=len(te),
                                 auc_test=roc_auc_score(te["label"], p), pr_test=average_precision_score(te["label"], p),
                                 auc_fit=roc_auc_score(trva["label"], final.predict_proba(trva[cols])[:, 1])))
            print(dname, "seed", seed, "xong", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("data_vn/national/compare_100_250.csv", index=False)
    print(res.groupby(["model", "data"])[["auc_test", "pr_test", "auc_fit"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
