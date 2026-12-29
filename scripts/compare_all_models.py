#!/usr/bin/env python3
"""So sánh mọi model trong train_3way.families() trên dữ liệu toàn quốc, với hai cách tạo điểm nền.

Cùng quy trình như compare_100_250.py: mỗi khối 10 km được băm (theo seed) vào train 70% / val 15% / test 15%,
lặp N_SEEDS lần. Mỗi lần: chọn tham số trên VAL, fit lại trên TRAIN+VAL, chấm TEST một lần.
Mọi model dùng chung đúng các cách chia đó, nên so được từng cặp.

Chạy:  PYTHONPATH=scripts .venv/bin/python scripts/compare_all_models.py   ->  data_vn/national/compare_all_models.csv
"""
from __future__ import annotations

import time
import warnings

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from compare_100_250 import side
from train_3way import META, families, grid

warnings.filterwarnings("ignore")
N_SEEDS = 10
DATA = {
    "nền ngẫu nhiên": "data_vn/national/r100.csv",
    "nền bắt cặp theo đường": "data_vn/national/r100_matched.csv",
}
OUT = "data_vn/national/compare_all_models.csv"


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
                t0 = time.time()
                best = (-1.0, None)
                for params in grid(space):
                    auc = roc_auc_score(va["label"], build(**params).fit(tr[cols], tr["label"]).predict_proba(va[cols])[:, 1])
                    if auc > best[0]: best = (auc, params)
                final = build(**best[1]).fit(trva[cols], trva["label"])
                p = final.predict_proba(te[cols])[:, 1]
                rows.append(dict(data=dname, seed=seed, model=name, n=len(ds), n_pos=int(ds["label"].sum()),
                                 n_train=len(tr), n_val=len(va), n_test=len(te),
                                 params=", ".join(f"{k}={v}" for k, v in best[1].items()),
                                 auc_val=best[0], auc_test=roc_auc_score(te["label"], p),
                                 pr_test=average_precision_score(te["label"], p),
                                 auc_fit=roc_auc_score(trva["label"], final.predict_proba(trva[cols])[:, 1]),
                                 seconds=time.time() - t0))
            pd.DataFrame(rows).to_csv(OUT, index=False)
            print(dname, "seed", seed, "xong", flush=True)
    res = pd.DataFrame(rows)
    print(res.groupby(["data", "model"])[["auc_test", "pr_test", "auc_fit"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
