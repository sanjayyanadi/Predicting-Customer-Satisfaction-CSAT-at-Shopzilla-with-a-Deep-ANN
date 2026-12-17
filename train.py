"""End-to-end training pipeline (staged so each stage can run independently).

    python train.py --stage main      # split, baselines, final ANN models  (~3 min)
    python train.py --stage ablation  # loss-function ablation               (~2.5 min)
    python train.py --stage cv        # 5-fold CV of the ANN                 (~3.5 min)
    python train.py --stage explain   # permutation importance + PDP        (~2 min)
    python train.py --stage all
"""
import argparse, json, os, pickle, time
import numpy as np
import pandas as pd
import keras
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from src.features import load_dataset, CAT_COLS, NUM_COLS
from src.model import build_model, fit, to_inputs, class_sample_weights, class_weight_vec
from src.evaluate import metrics, expected_score, prior_correct, metrics_both

keras.utils.disable_interactive_logging()
DATA = "data/eCommerce_Customer_support_data.csv"
ART = "artifacts"
SEED = 42
os.makedirs(ART, exist_ok=True)


def predict(model, X, use_text):
    return model.predict(to_inputs(X, use_text), batch_size=4096, verbose=0)


def get_split(y):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=SEED)
    tr, va = train_test_split(tr, test_size=0.1765, stratify=y[tr], random_state=SEED)  # 70/15/15
    return tr, va, te


def best_threshold(y_val, p_val):
    """Threshold on P(CSAT<=2) maximising F1 for 'dissatisfied' on the validation set."""
    d, s = (y_val <= 1).astype(int), p_val[:, :2].sum(1)
    grid = np.linspace(0.05, 0.9, 86)
    f1s = [f1_score(d, s >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def dissat_report(y, p, thr):
    d, pred = (y <= 1).astype(int), (p[:, :2].sum(1) >= thr).astype(int)
    return {"threshold": thr, "precision": precision_score(d, pred), "recall": recall_score(d, pred),
            "f1": f1_score(d, pred)}


def stage_main():
    raw, df, X, y = load_dataset(DATA)
    tr, va, te = get_split(y)
    np.savez(f"{ART}/split.npz", tr=tr, va=va, te=te)
    Xtr, Xva, Xte, ytr, yva, yte = X.iloc[tr], X.iloc[va], X.iloc[te], y[tr], y[va], y[te]
    out, probs = {}, {}

    # --- baselines -------------------------------------------------------------------------
    prior = np.bincount(ytr, minlength=5) / len(ytr)
    probs["majority"] = np.tile(prior, (len(yte), 1))

    t = time.time()
    enc = lambda D: np.column_stack([D[c].astype("category").cat.codes if False else D[c] for c in CAT_COLS])
    cats = {c: {v: i for i, v in enumerate(Xtr[c].value_counts().index)} for c in CAT_COLS}
    def hgb_X(D):
        cols = [D[c].map(cats[c]).fillna(-1).astype(int).values for c in CAT_COLS]
        return np.column_stack(cols + [D[NUM_COLS].values])
    sw, _ = class_sample_weights(ytr)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                         categorical_features=list(range(len(CAT_COLS))),
                                         early_stopping=True, random_state=SEED)
    # HGB needs categorical codes < max_bins(255): cap by collapsing rare categories
    for c in CAT_COLS:
        top = {v: i for i, v in enumerate(Xtr[c].value_counts().index[:200])}
        cats[c] = top
    hgb.fit(hgb_X(Xtr), ytr, sample_weight=sw)
    probs["hgb"] = hgb.predict_proba(hgb_X(Xte))
    print(f"HGB baseline done in {time.time()-t:.0f}s")

    # --- ANN: structured (real-time) and structured+remarks --------------------------------
    hist = {}
    for name, use_text in [("ann", False), ("ann_text", True)]:
        t = time.time()
        m = build_model(Xtr, use_text=use_text)
        h = fit(m, Xtr, ytr, Xva, yva, use_text=use_text)
        hist[name] = {k: [float(v) for v in vs] for k, vs in h.history.items()}
        probs[name] = predict(m, Xte, use_text)
        pv = predict(m, Xva, use_text)
        thr = best_threshold(yva, pv)
        out[name + "_dissat"] = dissat_report(yte, probs[name], thr)
        m.save(f"{ART}/csat_{name}.keras")
        np.save(f"{ART}/val_probs_{name}.npy", pv)
        print(f"{name}: {len(h.history['loss'])} epochs, {time.time()-t:.0f}s, params={m.count_params():,}")

    w = class_weight_vec(ytr)
    out["class_weights"] = w.tolist()
    out["test_metrics"] = {k: metrics_both(yte, p, w) for k, p in probs.items()}
    # the majority baseline was never class-weighted, so it has no 'calibrated' variant
    out["test_metrics"]["majority"]["calibrated"] = out["test_metrics"]["majority"]["balanced"]
    np.savez(f"{ART}/test_probs.npz", y=yte, **probs)
    json.dump(out, open(f"{ART}/main_results.json", "w"), indent=2)
    json.dump(hist, open(f"{ART}/history.json", "w"))

    # metadata for the deployment app
    meta = {
        "categories": {c: sorted(X[c].value_counts().index[:300].tolist()) for c in
                       ["channel", "tenure", "shift", "product_category", "manager"]},
        "category_to_sub": df.groupby("category")["sub_category"].agg(lambda s: sorted(s.unique())).to_dict(),
        "supervisor_to_manager": df.groupby("supervisor")["manager"].agg(lambda s: s.value_counts().index[0]).to_dict(),
        "agents": sorted(df["agent"].unique().tolist()),
        "agent_to_supervisor": df.groupby("agent")["supervisor"].agg(lambda s: s.value_counts().index[0]).to_dict(),
        "agent_to_tenure": df.groupby("agent")["tenure"].agg(lambda s: s.value_counts().index[0]).to_dict(),
        "cities": ["Unknown"] + df["city"].value_counts().index[:50].tolist(),
        "class_weights": w.tolist(),
        "dissat_threshold": {"ann": out["ann_dissat"]["threshold"], "ann_text": out["ann_text_dissat"]["threshold"]},
    }
    json.dump(meta, open(f"{ART}/meta.json", "w"))
    for k, v in out["test_metrics"].items():
        print(k, {a: {x: round(y_, 3) for x, y_ in b.items() if x in ("accuracy","macro_f1","qwk","rmse","mae_median","auc_dissatisfied")} for a, b in v.items()})


def _setup():
    raw, df, X, y = load_dataset(DATA)
    tr, va, te = get_split(y)
    return X, y, tr, va, te


def stage_ablation():
    X, y, tr, va, te = _setup()
    Xtr, Xva, Xte, ytr, yva, yte = X.iloc[tr], X.iloc[va], X.iloc[te], y[tr], y[va], y[te]
    w = class_weight_vec(ytr)
    res = {}

    # ablation: plain cross-entropy vs ordinal-aware loss (same seed/arch)
    for name, lam in [("plain_ce", 0.0), ("ordinal_aware_0.15", 0.15), ("ordinal_aware_0.4", 0.4)]:
        m = build_model(Xtr, use_text=False, lam=lam)
        fit(m, Xtr, ytr, Xva, yva)
        res.setdefault("loss_ablation", {})[name] = metrics_both(yte, predict(m, Xte, False), w)
        print(name, {k: round(v, 3) for k, v in res["loss_ablation"][name]["calibrated"].items()})
    json.dump(res, open(f"{ART}/ablation_results.json", "w"), indent=2)


def stage_cv():
    X, y, tr, va, te = _setup()
    res = {}

    # 5-fold stratified CV on train+val (test untouched)
    idx = np.concatenate([tr, va])
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = []
    for k, (a, b) in enumerate(skf.split(idx, y[idx])):
        A, B = idx[a], idx[b]
        A_tr, A_va = train_test_split(A, test_size=0.1, stratify=y[A], random_state=SEED)
        m = build_model(X.iloc[A_tr], use_text=False)
        fit(m, X.iloc[A_tr], y[A_tr], X.iloc[A_va], y[A_va])
        wk = class_weight_vec(y[A_tr])
        folds.append(metrics_both(y[B], predict(m, X.iloc[B], False), wk))
        print("fold", k, {k2: round(v, 3) for k2, v in folds[-1]["balanced"].items()})
    res["cv_folds"] = folds
    res["cv_summary"] = {v: {k: {"mean": float(np.mean([f[v][k] for f in folds])),
                                 "std": float(np.std([f[v][k] for f in folds]))} for k in folds[0][v]}
                         for v in ("balanced", "calibrated")}
    json.dump(res, open(f"{ART}/cv_results.json", "w"), indent=2)


def stage_explain():
    X, y, tr, va, te = _setup()
    w = class_weight_vec(y[tr])
    Xte, yte = X.iloc[te].reset_index(drop=True), y[te]
    model = keras.saving.load_model(f"{ART}/csat_ann.keras", compile=False)
    rng = np.random.default_rng(SEED)
    def both(Xx):
        p = predict(model, Xx, False)
        a, b = metrics(yte, p), metrics(yte, prior_correct(p, w))
        return {"rmse": b["rmse"], "qwk": a["qwk"], "auc_dissatisfied": a["auc_dissatisfied"]}
    base = both(Xte)
    groups = {
        "Response time": ["log_response_min", "resp_negative", "resp_over_1h", "resp_over_1d"],
        "Time of report (hour/day)": ["hour_sin", "hour_cos", "dow", "day_of_month", "is_weekend"],
        "Order / price info": ["has_order_info", "log_order_to_report_hrs", "has_price", "log_item_price"],
        "Channel": ["channel"], "Category": ["category"], "Sub-category": ["sub_category"],
        "Product category": ["product_category"], "Agent tenure": ["tenure"], "Agent shift": ["shift"],
        "Supervisor": ["supervisor"], "Manager": ["manager"], "Agent": ["agent"], "Customer city": ["city"],
    }
    imp = {}
    for g, cols in groups.items():
        d_mae, d_qwk = [], []
        for _ in range(3):
            Xp = Xte.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xte[cols].values[perm]
            mm = both(Xp)
            d_mae.append(mm["rmse"] - base["rmse"]); d_qwk.append(base["qwk"] - mm["qwk"])
        imp[g] = {"rmse_increase": float(np.mean(d_mae)), "qwk_drop": float(np.mean(d_qwk)),
                  "auc_dissat_drop": float(base["auc_dissatisfied"] - mm["auc_dissatisfied"])}
        print(g, {k: round(v, 4) for k, v in imp[g].items()})

    # partial dependence of response time
    samp = Xte.sample(4000, random_state=SEED).reset_index(drop=True)
    pdp = []
    for mins in [0, 1, 2, 5, 10, 30, 60, 120, 240, 480, 1440, 2880]:
        Xs = samp.copy()
        Xs["log_response_min"] = np.log1p(mins); Xs["resp_negative"] = 0.0
        Xs["resp_over_1h"] = float(mins > 60); Xs["resp_over_1d"] = float(mins > 1440)
        p = predict(model, Xs, False); pc = prior_correct(p, w)
        pdp.append({"minutes": mins, "expected_csat": float(expected_score(pc).mean()),
                    "p_dissatisfied": float(pc[:, :2].sum(1).mean())})
    json.dump({"importance": imp, "pdp": pdp}, open(f"{ART}/explain_results.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["main", "ablation", "cv", "explain", "all"])
    a = ap.parse_args()
    if a.stage in ("main", "all"): stage_main()
    if a.stage in ("ablation", "all"): stage_ablation()
    if a.stage in ("cv", "all"): stage_cv()
    if a.stage in ("explain", "all"): stage_explain()
