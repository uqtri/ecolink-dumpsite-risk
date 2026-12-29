#!/usr/bin/env python3
"""Bảng 5.3 (xếp hạng trên lưới TP.HCM) và Bảng 5.4 (vai trò từng đặc trưng) trên bộ 2k, điểm nền ngẫu nhiên.

Bảng 5.3: lần lượt giữ lại một khối 10 km của lưới, huấn luyện trên mọi điểm toàn quốc ngoài khối đó, chấm các ô của khối.
          Khoảng tin cậy 95%: bootstrap theo khối 3 km.
Bảng 5.4: đúng 10 cách chia 70/15/15 của compare_all_models.py; mỗi bộ đặc trưng chọn lại tham số trên VAL.

Chạy:  PYTHONPATH=scripts .venv/bin/python scripts/eval_grid_ablation.py   ->  outputs_2k_random/bang_5_3.csv, bang_5_4.csv
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from compare_100_250 import side
from train_3way import families, grid

warnings.filterwarnings("ignore")
OUT = "outputs_2k_random"
# giữ đúng thứ tự cột của r100.csv: LightGBM lấy mẫu cột theo vị trí nên đổi thứ tự là đổi kết quả
COLS = ["dist_main_road", "dist_marketplace", "dist_canal", "dist_entertainment", "n_market", "n_restaurant", "pop_density"]
COLS3 = ["dist_main_road", "dist_canal", "pop_density"]
# tham số của mô hình đang vận hành
P = dict(num_leaves=4, n_estimators=100, learning_rate=.03, min_child_samples=10, reg_lambda=1.0, subsample=.8,
         subsample_freq=1, colsample_bytree=.8, random_state=42, verbose=-1, n_jobs=1)
AREAS = [.05, .1, .2, .3, .5]


def run_split(ds, seed, name, cols):
    build, space = families()["lightgbm"]
    fit = lambda p, d: build(**p).set_params(n_jobs=1).fit(d[cols], d["label"])
    s = ds["block10k"].map(lambda b: side(b, seed))
    tr, va, te = ds[s == "train"], ds[s == "val"], ds[s == "test"]
    auc = lambda m, d: roc_auc_score(d["label"], m.predict_proba(d[cols])[:, 1])
    best = (-1.0, None)
    for p in grid(space):
        a = auc(fit(p, tr), va)
        if a > best[0]: best = (a, p)
    return dict(seed=seed, bo=name, auc=auc(fit(best[1], pd.concat([tr, va])), te))


def main() -> None:
    ds = pd.read_csv("data_vn/national/r100.csv")
    g = pd.read_csv(f"{OUT}/risk_grid.csv")
    xy = np.c_[Transformer.from_crs(4326, 32648, always_xy=True).transform(g.lon.values, g.lat.values)]
    pos = ds.loc[ds.label == 1, ["x", "y"]].to_numpy()
    dist, i = cKDTree(xy).query(pos)
    y = np.zeros(len(g), int); y[np.unique(i[dist <= 177])] = 1
    b10 = np.array([f"{int(a // 10000)}_{int(b // 10000)}" for a, b in xy])
    b3 = np.array([f"{int(a // 3000)}_{int(b // 3000)}" for a, b in xy])

    S = {k: np.zeros(len(g)) for k in ("bay_dac_trung", "duong_kenh_dan_so", "chi_duong", "mat_do_diem_da_biet")}
    for b in np.unique(b10):
        k, c = (ds.block10k != b).to_numpy(), b10 == b
        for name, cols in (("bay_dac_trung", COLS), ("duong_kenh_dan_so", COLS3)):
            S[name][c] = lgb.LGBMClassifier(**P).fit(ds.loc[k, cols], ds.label[k]).predict_proba(g.loc[c, cols])[:, 1]
        S["chi_duong"][c] = -g.dist_main_road[c]
        known = pos[k[ds.label == 1]]
        d2 = ((xy[c][:, None] - known[None]) ** 2).sum(-1)
        S["mat_do_diem_da_biet"][c] = np.log(np.exp(-d2 / (2 * 3000 ** 2)).sum(1) + 1e-300)

    def cover(s, y, a):  # phần điểm rác nằm trong a% ô có điểm cao nhất; ô bằng điểm được tính theo tỷ lệ
        n = a * len(s); t = np.sort(s)[::-1][int(np.ceil(n)) - 1]
        hi, eq = s > t, s == t
        return (y[hi].sum() + y[eq].sum() * (n - hi.sum()) / eq.sum()) / y.sum()

    rng = np.random.default_rng(42); ub = np.unique(b3); idx = {b: np.where(b3 == b)[0] for b in ub}
    boots = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(2000)]
    A = {k: np.array([roc_auc_score(y[t], s[t]) for t in boots]) for k, s in S.items()}
    ci = lambda v: np.percentile(v, [2.5, 97.5]).round(3).tolist()
    rows = [dict(phuong_an=k, auc=roc_auc_score(y, s), lo=ci(A[k])[0], hi=ci(A[k])[1],
                 **{f"{a:.0%}": 100 * cover(s, y, a) for a in AREAS}) for k, s in S.items()]
    t3 = pd.DataFrame(rows); t3.to_csv(f"{OUT}/bang_5_3.csv", index=False)
    print("số ô", len(g), "ô có điểm rác", y.sum(), "khối 10 km", len(np.unique(b10)), "khối 3 km", len(ub))
    print(t3.round(3).to_string(index=False))
    m = S["bay_dac_trung"]
    print("bao phủ 10%, KTC 95%:", ci([100 * cover(m[t], y[t], .1) for t in boots]))
    for k in list(S)[1:]:
        print("chênh AUC so với", k, round(roc_auc_score(y, m) - roc_auc_score(y, S[k]), 3), ci(A["bay_dac_trung"] - A[k]))
    pd.DataFrame({**S, "y": y}).to_csv(f"{OUT}/diem_luoi_ngoai_mau.csv", index=False)

    sets = {"du_bay": COLS, "duong_kenh_dan_so": COLS3}
    sets |= {f"chi:{c}": [c] for c in COLS} | {f"bo:{c}": [d for d in COLS if d != c] for c in COLS}
    r = pd.DataFrame(Parallel(n_jobs=-2)(delayed(run_split)(ds, s, n, c) for s in range(10) for n, c in sets.items()))
    r.to_csv(f"{OUT}/bang_5_4.csv", index=False)
    w = r.pivot(index="seed", columns="bo", values="auc")
    d = w.sub(w["du_bay"], axis=0)
    print(pd.DataFrame(dict(auc=w.mean(), sd=w.std(), chenh=d.mean(), sd_chenh=d.std(), so_lan_thap_hon=(d < 0).sum())).round(3).to_string())


if __name__ == "__main__":
    main()
