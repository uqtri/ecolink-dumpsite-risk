#!/usr/bin/env python3
"""Train / val / test theo khối không gian 10 km (cột split3 do build_national_dataset.py tạo).

Quy trình, mỗi mô hình:
  1. Với từng tổ hợp tham số: fit trên TRAIN, chấm AUC trên VAL  -> chọn tổ hợp tốt nhất theo VAL.
  2. Fit lại trên TRAIN+VAL với tham số đã chọn, chấm trên TEST đúng MỘT lần (TEST không dùng để chỉnh gì).
  3. Khoảng tin cậy 95% của AUC_test bằng bootstrap (vì chỉ vài trăm dòng test).
Ngoài ra có mốc 'gan_diem_bai_rac': chấm điểm theo khoảng cách tới điểm dương gần nhất trong TRAIN (không dùng đặc trưng OSM).
Kết quả tự ghi vào docs/Chi tiết các lần chạy.md.

Chạy:  PYTHONPATH=scripts .venv/bin/python scripts/train_3way.py [data_vn/national/dataset.csv] [--tag ...] [--note ...]
"""
from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import joblib

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
META = ["x", "y", "parent_id", "label", "province", "source", "lat", "lon", "block", "block10k", "split3", "ward"]
SEED = 42


def families():
    """Tên -> (hàm dựng model từ tham số, lưới tham số)."""
    return {
        "logistic": (lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)),
                     {"C": [0.01, 0.05, 0.3, 1.0, 10.0]}),
        "mot_cay": (lambda depth, leaf: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED),
                    {"depth": [2, 3, 4], "leaf": [15, 30]}),
        "random_forest": (lambda leaf: RandomForestClassifier(n_estimators=500, min_samples_leaf=leaf, max_features="sqrt",
                                                              random_state=SEED, n_jobs=-1),
                          {"leaf": [5, 10, 20, 40]}),
        "lightgbm": (lambda leaves, n, lr, child, lam: lgb.LGBMClassifier(
            num_leaves=leaves, n_estimators=n, learning_rate=lr, min_child_samples=child, reg_lambda=lam,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1),
            {"leaves": [4, 8, 15], "n": [100, 300], "lr": [0.03, 0.05], "child": [10, 25], "lam": [1.0, 10.0]}),
        # Boosting kiểu XGBoost: cùng họ với LightGBM, cây mọc theo tầng (max_depth) thay vì theo lá.
        "xgboost": (lambda depth, n, lr, lam: XGBClassifier(
            max_depth=depth, n_estimators=n, learning_rate=lr, reg_lambda=lam, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbosity=0),
            {"depth": [2, 3, 4], "n": [100, 300], "lr": [0.03, 0.05], "lam": [1.0, 10.0]}),
        # Boosting đời đầu: mỗi cây chỉ hỏi 1 câu (gốc cây), cây sau dồn trọng số vào điểm cây trước đoán sai.
        "adaboost": (lambda n, lr: AdaBoostClassifier(n_estimators=n, learning_rate=lr, random_state=SEED),
                     {"n": [50, 200], "lr": [0.1, 0.5, 1.0]}),
        # SVM nhân RBF: tìm ranh giới cong tách hai nhóm, dựa trên khoảng cách giữa các điểm nên phải chuẩn hoá.
        "svm": (lambda C, gamma: make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, probability=True, random_state=SEED)),
                {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01]}),
    }


def grid(space: dict):
    keys = list(space)
    for vals in itertools.product(*[space[k] for k in keys]):
        yield dict(zip(keys, vals))


def boot_ci(y, p, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y)); out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        if y[s].min() != y[s].max(): out.append(roc_auc_score(y[s], p[s]))
    return np.percentile(out, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="data_vn/national/dataset.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--log", default="docs/Chi tiết các lần chạy.md")
    ap.add_argument("--save-dir", default="models", help="lưu mô hình đã chấm test (fit trên train+val); rỗng = không lưu")
    a = ap.parse_args()

    ds = pd.read_csv(a.dataset)
    cols = [c for c in ds.columns if c not in META]
    tr, va, te = (ds[ds["split3"] == s] for s in ("train", "val", "test"))
    trva = pd.concat([tr, va])
    print(f"train {len(tr)} ({int(tr.label.sum())} dương) | val {len(va)} ({int(va.label.sum())}) | test {len(te)} ({int(te.label.sum())}) | {len(cols)} đặc trưng")
    ytr, yva, yte = tr["label"].to_numpy(), va["label"].to_numpy(), te["label"].to_numpy()

    rows = []
    # mốc: gần điểm bãi rác đã biết (chỉ dùng điểm dương của TRAIN)
    pos_xy = tr.loc[tr.label == 1, ["x", "y"]].to_numpy()
    tree = cKDTree(pos_xy)
    def near_score(d):  # điểm càng cao càng gần điểm dương đã biết
        return -tree.query(d[["x", "y"]].to_numpy(), k=1)[0]
    # với train+val ở bước cuối, điểm dương của VAL cũng được dùng
    tree_final = cKDTree(trva.loc[trva.label == 1, ["x", "y"]].to_numpy())
    pte = -tree_final.query(te[["x", "y"]].to_numpy(), k=1)[0]
    lo, hi = boot_ci(yte, pte)
    rows.append(dict(model="gan_diem_bai_rac (mốc)", params="khoảng cách tới điểm dương gần nhất", AUC_val=roc_auc_score(yva, near_score(va)),
                     PR_val=average_precision_score(yva, near_score(va)), AUC_test=roc_auc_score(yte, pte), AUC_lo=lo, AUC_hi=hi,
                     PR_test=average_precision_score(yte, pte), AUC_fit=np.nan))

    probs, finals = {}, {}
    for name, (build, space) in families().items():
        best = (-1, None, None)
        for params in grid(space):
            m = build(**params).fit(tr[cols], ytr)
            auc = roc_auc_score(yva, m.predict_proba(va[cols])[:, 1])
            if auc > best[0]: best = (auc, params, m)
        auc_va, params, m = best
        pr_va = average_precision_score(yva, m.predict_proba(va[cols])[:, 1])
        final = build(**params).fit(trva[cols], trva["label"].to_numpy())  # fit lại trên train+val, chấm test đúng một lần
        pt = final.predict_proba(te[cols])[:, 1]
        probs[name] = pt
        finals[name] = (final, params)
        lo, hi = boot_ci(yte, pt)
        rows.append(dict(model=name, params=", ".join(f"{k}={v}" for k, v in params.items()), AUC_val=auc_va, PR_val=pr_va,
                         AUC_test=roc_auc_score(yte, pt), AUC_lo=lo, AUC_hi=hi, PR_test=average_precision_score(yte, pt),
                         AUC_fit=roc_auc_score(trva["label"], final.predict_proba(trva[cols])[:, 1])))
        print(f"  {name:14s} val {auc_va:.3f} -> test {rows[-1]['AUC_test']:.3f} [{lo:.3f}, {hi:.3f}]  ({rows[-1]['params']})")

    res = pd.DataFrame(rows).sort_values("AUC_test", ascending=False).reset_index(drop=True)
    # AUC test theo vùng (chỉ khi đủ dòng): cho biết model có giỏi ở mọi nơi hay chỉ ở thành phố lớn
    best_name = res.loc[~res["model"].str.contains("mốc"), "model"].iloc[0]
    reg = {}
    pt = probs[best_name]
    for label, mask in {"Hà Nội": te.province.eq("Hà Nội"), "TP Hồ Chí Minh": te.province.eq("TP Hồ Chí Minh"),
                        "tỉnh khác": ~te.province.isin(["Hà Nội", "TP Hồ Chí Minh"])}.items():
        mk = mask.to_numpy()
        if mk.sum() >= 20 and yte[mk].min() != yte[mk].max():
            reg[label] = (int(mk.sum()), roc_auc_score(yte[mk], pt[mk]))
    print("\n", res[["model", "AUC_val", "AUC_test", "AUC_lo", "AUC_hi", "PR_test", "AUC_fit"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nTheo vùng ({best_name}, test):", {k: f"n={n}, AUC={v:.3f}" for k, (n, v) in reg.items()})

    if a.save_dir:  # lưu mô hình tốt nhất đúng như đã chấm: fit trên train+val, TEST chưa từng được học
        out = Path(a.save_dir); out.mkdir(parents=True, exist_ok=True)
        model, params = finals[best_name]
        row = res[res["model"] == best_name].iloc[0]
        meta = dict(model=best_name, params=params, features=cols, dataset=a.dataset, tag=a.tag,
                    auc_test=float(row["AUC_test"]), auc_test_ci95=[float(row["AUC_lo"]), float(row["AUC_hi"])],
                    fit_on="train+val", n_fit=int(len(trva)))
        path = out / f"{Path(a.dataset).stem}_{best_name}.joblib"
        joblib.dump({"model": model, "meta": meta}, path)
        print(f"Đã lưu mô hình {best_name} vào {path}")
    if a.log:
        from model_log import append_split_run
        append_split_run(a.log, a.tag or "toàn quốc", a.dataset, ds, cols, res, best_name, reg, (len(tr), len(va), len(te)), a.note)


if __name__ == "__main__":
    main()
