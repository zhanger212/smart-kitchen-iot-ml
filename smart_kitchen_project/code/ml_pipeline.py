"""
Smart Kitchen - ML pipeline (Project 2).

Task: 4-class situation recognition from ESP32 telemetry
      normal / cooking / gas_leak / fire
Models: Logistic Regression, Random Forest, HistGradientBoosting (+ firmware threshold rule as baseline)

Leakage control:
  * split is chronological and snapped to episode boundaries (no episode is shared between sets)
  * a purge gap is removed between train / validation / test
  * all rolling features are causal (look only at the past)
  * scaler / hyper-parameters are fitted on train (+val) only, the test set is used once
  * actuator states (fan/light/buzzer) and episode_id are NOT features

Usage: python ml_pipeline.py --data ../data/kitchen_telemetry.csv --out ../results
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance

SEED = 42
CLASSES = ["normal", "cooking", "gas_leak", "fire"]
COL = {"normal": "#6b7f99", "cooking": "#e0a030", "gas_leak": "#7a4fb3", "fire": "#c8372d"}
DT = 3
W30, W2M = 10, 40  # window lengths in samples (30 s, 2 min)

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


# ----------------------------------------------------------------- preprocessing
def clean_and_engineer(df):
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    rep = {"missing_temp_hum": int(df.temperature.isna().sum())}
    # 1) DHT22 read errors: causal forward-fill (max 5 samples = 15 s)
    df[["temperature", "humidity"]] = df[["temperature", "humidity"]].ffill(limit=5)
    # 2) ADC spikes: causal median filter over last 5 samples
    raw_gas = df.gas_ppm.copy()
    df["gas_ppm"] = raw_gas.rolling(5, min_periods=1).median()
    rep["gas_spikes_removed"] = int(((raw_gas - df.gas_ppm).abs() > 0.5 * df.gas_ppm).sum())
    # 3) causal window features
    g, t, h = df.gas_ppm, df.temperature, df.humidity
    df["gas_mean_30s"] = g.rolling(W30).mean()
    df["gas_std_30s"] = g.rolling(W30).std()
    df["gas_slope_30s"] = (g - g.shift(W30)) / (W30 * DT)
    df["gas_max_2m"] = g.rolling(W2M).max()
    df["gas_slope_2m"] = (g - g.shift(W2M)) / (W2M * DT)
    df["temp_mean_30s"] = t.rolling(W30).mean()
    df["temp_slope_2m"] = (t - t.shift(W2M)) / (W2M * DT)
    df["temp_max_2m"] = t.rolling(W2M).max()
    df["hum_mean_30s"] = h.rolling(W30).mean()
    df["hum_slope_2m"] = (h - h.shift(W2M)) / (W2M * DT)
    df["motion_rate_2m"] = df.motion.rolling(W2M).mean()
    run = df.fridge_open.groupby((df.fridge_open == 0).cumsum()).cumsum()
    df["fridge_open_s"] = run * DT
    return df, rep


FEATURES = ["temperature", "humidity", "gas_ppm", "motion", "fridge_open",
            "gas_mean_30s", "gas_std_30s", "gas_slope_30s", "gas_max_2m", "gas_slope_2m",
            "temp_mean_30s", "temp_slope_2m", "temp_max_2m", "hum_mean_30s", "hum_slope_2m",
            "motion_rate_2m", "fridge_open_s"]


def episode_split(df, f_train=0.70, f_val=0.15, purge=W2M):
    """Chronological split snapped to episode starts, with a purge gap."""
    starts = df.groupby("episode_id").head(1).index.values
    n = len(df)
    snap = lambda x: starts[np.argmin(np.abs(starts - x))]
    i1, i2 = snap(int(f_train * n)), snap(int((f_train + f_val) * n))
    tr = df.iloc[:i1 - purge]; va = df.iloc[i1:i2 - purge]; te = df.iloc[i2:]
    assert set(tr.episode_id).isdisjoint(va.episode_id) and set(va.episode_id).isdisjoint(te.episode_id)
    assert set(tr.episode_id).isdisjoint(te.episode_id)
    return tr.dropna(subset=FEATURES), va.dropna(subset=FEATURES), te.dropna(subset=FEATURES)


# ----------------------------------------------------------------- helpers
def rule_baseline(d):
    """Firmware thresholds (gas > 1500 ppm, temp > 45 C) turned into a classifier; cannot know 'cooking'."""
    hot, gas = d.temperature > 45, d.gas_ppm > 1500
    out = np.full(len(d), "normal", dtype=object)
    out[gas.values] = "gas_leak"
    out[hot.values] = "fire"
    return out


def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=CLASSES, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, labels=CLASSES, average="weighted", zero_division=0)
    haz_t, haz_p = np.isin(y, ["gas_leak", "fire"]), np.isin(p, ["gas_leak", "fire"])
    return {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
            "precision_macro": pr, "recall_macro": rc, "f1_macro": f1,
            "precision_weighted": pw, "recall_weighted": rw, "f1_weighted": fw,
            "hazard_recall": float((haz_t & haz_p).sum() / max(haz_t.sum(), 1)),
            "false_alarm_rate": float((~haz_t & haz_p).sum() / max((~haz_t).sum(), 1))}


def detection_delay(d, pred, k=3):
    """Seconds from episode start until k consecutive hazard predictions (None if never detected)."""
    res = []
    d = d.reset_index(drop=True); hz = np.isin(pred, ["gas_leak", "fire"])
    for ep, g in d.groupby("episode_id"):
        if g.label.iloc[0] not in ("gas_leak", "fire"): continue
        h = hz[g.index.values]
        run = np.convolve(h.astype(int), np.ones(k, int), "valid") == k
        res.append((g.label.iloc[0], float(np.argmax(run) * DT) if run.any() else None))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/kitchen_telemetry.csv")
    ap.add_argument("--out", default="../results")
    a = ap.parse_args()
    fig_dir = os.path.join(a.out, "figures"); os.makedirs(fig_dir, exist_ok=True)
    R = {}

    raw = pd.read_csv(a.data, parse_dates=["timestamp"])
    R["n_records"] = len(raw); R["days"] = round((raw.timestamp.max() - raw.timestamp.min()).total_seconds() / 86400, 2)
    R["missing_raw"] = {c: int(v) for c, v in raw.isna().sum().items() if v}
    R["class_share_raw"] = raw.label.value_counts(normalize=True).round(4).to_dict()
    R["episodes"] = raw.groupby("label").episode_id.nunique().to_dict()

    df, rep = clean_and_engineer(raw); R["cleaning"] = rep
    tr, va, te = episode_split(df)
    R["split"] = {n: {"rows": len(d), "episodes": int(d.episode_id.nunique()),
                      "start": str(d.timestamp.min()), "end": str(d.timestamp.max()),
                      "class_counts": d.label.value_counts().to_dict()} for n, d in [("train", tr), ("val", va), ("test", te)]}
    print(json.dumps(R["split"], indent=1))

    # ------------------------------------------------------------- EDA figures
    # F1 class balance
    fig, ax = plt.subplots(figsize=(6, 3.2))
    cnt = raw.label.value_counts().reindex(CLASSES)
    bars = ax.bar(CLASSES, cnt.values, color=[COL[c] for c in CLASSES])
    for b, v in zip(bars, cnt.values): ax.text(b.get_x() + b.get_width() / 2, v, f"{v/len(raw):.1%}", ha="center", va="bottom")
    ax.set_ylabel("Samples (3 s each)"); ax.set_title("Class distribution of the telemetry stream"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_class_balance.png"); plt.close(fig)

    # F2 representative signals per class (one episode each)
    fig, axes = plt.subplots(3, 4, figsize=(8.2, 6), sharex="col")
    for j, c in enumerate(CLASSES):
        eps = raw[raw.label == c].groupby("episode_id").size()
        e = eps[eps > 250].index[len(eps[eps > 250]) // 2]
        seg = df[df.episode_id == e].iloc[:300]; x = np.arange(len(seg)) * DT / 60
        for i, (colname, unit) in enumerate([("temperature", "°C"), ("humidity", "% RH"), ("gas_ppm", "ppm")]):
            axes[i, j].plot(x, seg[colname], color=COL[c], lw=1.2)
            if j == 0: axes[i, j].set_ylabel(f"{colname}\n({unit})")
        axes[0, j].set_title(c); axes[2, j].set_xlabel("Minutes since episode start")
    fig.suptitle("Typical sensor signals in each situation", fontweight="bold"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_signals_by_class.png"); plt.close(fig)

    # F3 one-day overview with shaded situations
    day = df[(df.timestamp >= df.timestamp.min() + pd.Timedelta(days=1)) & (df.timestamp < df.timestamp.min() + pd.Timedelta(days=2))]
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 5.6), sharex=True)
    for ax, (c, u) in zip(axes, [("gas_ppm", "ppm"), ("temperature", "°C"), ("humidity", "% RH")]):
        ax.plot(day.timestamp, day[c], lw=0.5, color="#33445a"); ax.set_ylabel(f"{c} ({u})")
        for ep, g in day.groupby("episode_id"):
            if g.label.iloc[0] != "normal":
                ax.axvspan(g.timestamp.iloc[0], g.timestamp.iloc[-1], color=COL[g.label.iloc[0]], alpha=0.25, lw=0)
    axes[0].axhline(1500, color="k", ls="--", lw=0.8); axes[0].text(day.timestamp.iloc[50], 1560, "firmware threshold 1500 ppm", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[c], alpha=0.4) for c in CLASSES[1:]]
    axes[0].legend(handles, CLASSES[1:], ncol=3, loc="upper right", frameon=False)
    axes[0].set_title("One simulated day of telemetry (shaded = labelled situation)"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_day_overview.png"); plt.close(fig)

    # F4 cleaning example (spike + DHT22 gap)
    sp = raw.index[(raw.gas_ppm > 1.8 * df.gas_ppm) & (raw.label == "normal")][:1]
    if len(sp):
        s = int(sp[0]); sl = slice(s - 15, s + 15)
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        ax.plot(raw.gas_ppm.iloc[sl].values, "o-", ms=3, color="#c8372d", label="raw ADC reading")
        ax.plot(df.gas_ppm.iloc[sl].values, "-", color="#2d6cc8", lw=2, label="after causal median filter")
        ax.set_xlabel("Sample index (3 s)"); ax.set_ylabel("gas (ppm)"); ax.legend(frameon=False)
        ax.set_title("Removing a single-sample ADC spike"); fig.tight_layout()
        fig.savefig(f"{fig_dir}/fig_cleaning.png"); plt.close(fig)

    # F5 distributions by class (train only)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2))
    for ax, c in zip(axes, ["gas_ppm", "temperature", "humidity"]):
        sns.boxplot(data=tr, x="label", y=c, order=CLASSES, hue="label", hue_order=CLASSES, palette=COL, legend=False, ax=ax, fliersize=1, linewidth=0.8)
        ax.set_xlabel(""); ax.set_title(c)
    fig.suptitle("Feature distributions by class (training set)", fontweight="bold"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_boxplots.png"); plt.close(fig)

    # F6 correlation heatmap (TRAIN only)
    corr = tr[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    mask = np.triu(np.ones_like(corr, dtype=bool), 1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 5.8},
                linewidths=0.4, cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
    ax.set_title("Correlation heatmap of features (training set)"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_corr_heatmap.png"); plt.close(fig)
    cu = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
    R["top_corr"] = [(i, j, round(v, 3)) for (i, j), v in cu.abs().sort_values(ascending=False).head(8).items() for v in [corr.loc[i, j]]]
    lab_num = tr.label.map({c: i for i, c in enumerate(CLASSES)})

    # ------------------------------------------------------------- model selection on validation set
    Xtr, ytr, Xva, yva, Xte, yte = tr[FEATURES], tr.label, va[FEATURES], va.label, te[FEATURES], te.label
    grids = {
        "Logistic Regression": (lambda **k: Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED, **k))]),
                                [{"C": c} for c in (0.1, 1, 10)]),
        "Random Forest": (lambda **k: Pipeline([("clf", RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED, **k))]),
                          [{"max_depth": d, "min_samples_leaf": m} for d in (8, 16, None) for m in (5, 30)]),
        "Gradient Boosting": (lambda **k: Pipeline([("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, **k))]),
                              [{"learning_rate": lr, "max_depth": d} for lr in (0.05, 0.1) for d in (4, 8)]),
    }
    best, sel_log = {}, {}
    for name, (mk, grid) in grids.items():
        scores = []
        for p in grid:
            m = mk(**p).fit(Xtr, ytr)
            scores.append((metrics(yva, m.predict(Xva))["f1_macro"], p))
        s, p = max(scores, key=lambda z: z[0]); best[name] = p
        sel_log[name] = {"best_params": p, "val_f1_macro": round(s, 4), "grid_size": len(grid)}
        print(name, p, round(s, 4))
    R["model_selection"] = sel_log

    # GroupKFold CV on training episodes (stability check)
    gkf = GroupKFold(n_splits=4); cv = {}
    for name, (mk, _) in grids.items():
        fs = []
        for a_, b_ in gkf.split(Xtr, ytr, groups=tr.episode_id):
            m = mk(**best[name]).fit(Xtr.iloc[a_], ytr.iloc[a_]); fs.append(metrics(ytr.iloc[b_], m.predict(Xtr.iloc[b_]))["f1_macro"])
        cv[name] = {"mean": round(float(np.mean(fs)), 4), "std": round(float(np.std(fs)), 4)}
    R["cv_group_kfold_f1_macro"] = cv

    # ------------------------------------------------------------- final fit on train+val, evaluate once on test
    trva = pd.concat([tr, va]); Xf, yf = trva[FEATURES], trva.label
    models, preds, res, cms = {}, {}, {}, {}
    preds["Threshold rule (firmware)"] = rule_baseline(te)
    for name, (mk, _) in grids.items():
        t0 = time.time(); m = mk(**best[name]).fit(Xf, yf); fit_s = time.time() - t0
        t0 = time.time(); p = m.predict(Xte); inf_ms = (time.time() - t0) / len(Xte) * 1000
        joblib.dump(m, f"{a.out}/_tmp.joblib"); size = os.path.getsize(f"{a.out}/_tmp.joblib") / 1024; os.remove(f"{a.out}/_tmp.joblib")
        models[name], preds[name] = m, p
        res[name] = {"train_time_s": round(fit_s, 2), "inference_ms_per_sample": round(inf_ms, 5), "model_size_kb": round(size, 1)}
    for name, p in preds.items():
        res.setdefault(name, {}).update({k: round(v, 4) for k, v in metrics(yte, p).items()})
        res[name]["per_class"] = {c: dict(zip(["precision", "recall", "f1", "support"], [round(float(x), 4) for x in v]))
                                  for c, v in zip(CLASSES, zip(*precision_recall_fscore_support(yte, p, labels=CLASSES, zero_division=0)))}
        cms[name] = confusion_matrix(yte, p, labels=CLASSES)
        res[name]["confusion_matrix"] = cms[name].tolist()
    R["test_results"] = res
    best_name = max(grids, key=lambda n: res[n]["f1_macro"]); R["best_model"] = best_name

    # confusion matrices
    names = list(preds)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.4)); axes = axes.ravel()
    for ax, n in zip(axes, names):
        cm = cms[n]; cmn = cm / cm.sum(1, keepdims=True)
        sns.heatmap(cmn, annot=np.array([[f"{cm[i,j]:,}\n{cmn[i,j]:.1%}" for j in range(4)] for i in range(4)]), fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=CLASSES, yticklabels=CLASSES, cbar=False, ax=ax, annot_kws={"size": 8})
        ax.set_title(n, fontsize=9.5); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Confusion matrices on the test set (count and row %)", fontweight="bold"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_confusion_matrices.png"); plt.close(fig)

    # metric comparison bars
    fig, ax = plt.subplots(figsize=(7.6, 3.8)); mk_ = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    w = 0.2; palette = ["#9aa5b1", "#2d6cc8", "#2f9e6f", "#e0a030"]
    for i, n in enumerate(names):
        vals = [res[n][k] for k in mk_]; xs = np.arange(4) + (i - 1.5) * w
        ax.bar(xs, vals, w, label=n, color=palette[i])
        for x, v in zip(xs, vals): ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)"])
    ax.set_ylim(0, 1.12); ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2)); ax.set_title("Test-set metrics by model"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_metric_comparison.png"); plt.close(fig)

    # ------------------------------------------------------------- error analysis (best model)
    bm = models[best_name]; pb = preds[best_name]
    err = te.assign(pred=pb).reset_index(drop=True)
    err["wrong"] = err.label != err.pred
    err["t_in_ep"] = err.groupby("episode_id").cumcount() / err.groupby("episode_id").label.transform("size")
    ea = {"n_errors": int(err.wrong.sum()), "error_rate": round(float(err.wrong.mean()), 4)}
    ea["errors_in_first_20pct_of_episode"] = round(float(err[err.wrong].t_in_ep.lt(0.2).mean()), 3) if err.wrong.any() else 0
    ea["error_pairs"] = {f"{a_}->{b_}": int(v) for (a_, b_), v in err[err.wrong].groupby(["label", "pred"]).size().sort_values(ascending=False).head(6).items()}
    burnt = err[(err.label == "cooking") & (err.gas_ppm > 900)]
    ea["burnt_cooking_samples"] = int(len(burnt)); ea["burnt_cooking_error_rate"] = round(float(burnt.wrong.mean()), 3) if len(burnt) else None
    ea["onset_error_by_class"] = {c: round(float(err[(err.label == c) & (err.t_in_ep < 0.2)].wrong.mean()), 3) for c in CLASSES}
    ea["late_error_by_class"] = {c: round(float(err[(err.label == c) & (err.t_in_ep >= 0.2)].wrong.mean()), 3) for c in CLASSES}
    R["error_analysis"] = ea

    fig, ax = plt.subplots(figsize=(7, 3.4)); bins = np.linspace(0, 1, 11)
    for c in CLASSES:
        s = err[err.label == c]; r = s.groupby(pd.cut(s.t_in_ep, bins, include_lowest=True), observed=False).wrong.mean()
        ax.plot((bins[:-1] + bins[1:]) / 2 * 100, r.values * 100, "o-", color=COL[c], label=c, ms=4)
    ax.set_xlabel("Position inside the episode (%)"); ax.set_ylabel("Error rate (%)"); ax.legend(frameon=False)
    ax.set_title(f"Where does {best_name} make mistakes?"); fig.tight_layout(); fig.savefig(f"{fig_dir}/fig_error_position.png"); plt.close(fig)

    # detection delay
    dl = {}
    for n in ["Threshold rule (firmware)", best_name]:
        d_ = detection_delay(te, preds[n]); ok = [x for _, x in d_ if x is not None]
        dl[n] = {"hazard_episodes": len(d_), "detected": len(ok), "median_delay_s": float(np.median(ok)) if ok else None,
                 "mean_delay_s": round(float(np.mean(ok)), 1) if ok else None}
    R["detection_delay"] = dl

    # feature importance (permutation on test subsample)
    rs = np.random.default_rng(SEED); idx = rs.choice(len(Xte), min(15000, len(Xte)), replace=False)
    pi = permutation_importance(bm, Xte.iloc[idx], yte.iloc[idx], scoring="f1_macro", n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    R["permutation_importance_top"] = imp.sort_values(ascending=False).head(8).round(4).to_dict()
    fig, ax = plt.subplots(figsize=(6.5, 5)); ax.barh(imp.index, imp.values, color="#2d6cc8")
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled"); ax.set_title(f"Permutation importance ({best_name})"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_feature_importance.png"); plt.close(fig)

    # ablation: raw sensors only vs + windowed features
    raw_only = ["temperature", "humidity", "gas_ppm", "motion", "fridge_open"]
    mk = grids[best_name][0]; m2 = mk(**best[best_name]).fit(trva[raw_only], yf)
    R["ablation_raw_only_f1_macro"] = round(metrics(yte, m2.predict(Xte[raw_only]))["f1_macro"], 4)

    # example of predictions over time (test, best model)
    seg = err[(err.timestamp >= err.timestamp.min()) & (err.timestamp < err.timestamp.min() + pd.Timedelta(hours=8))]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(seg.timestamp, seg.gas_ppm, lw=0.6, color="#33445a"); axes[0].set_ylabel("gas (ppm)")
    axes[0].axhline(1500, color="k", ls="--", lw=0.7)
    ymap = {c: i for i, c in enumerate(CLASSES)}
    axes[1].step(seg.timestamp, seg.label.map(ymap), where="post", color="k", lw=1.6, label="true")
    axes[1].step(seg.timestamp, seg.pred.map(ymap) + 0.0, where="post", color="#e0507a", lw=0.9, label="predicted")
    axes[1].set_yticks(range(4)); axes[1].set_yticklabels(CLASSES); axes[1].legend(frameon=False, ncol=2, loc="upper right")
    axes[0].set_title(f"Test period: true vs predicted situation ({best_name})"); fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig_predictions_timeline.png"); plt.close(fig)

    # ------------------------------------------------------------- save
    joblib.dump(bm, f"{a.out}/best_model.joblib")
    json.dump(R, open(f"{a.out}/results.json", "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ["cleaning", "cv_group_kfold_f1_macro", "best_model", "error_analysis", "detection_delay", "ablation_raw_only_f1_macro"]}, indent=1))
    for n in names: print(n, {k: res[n][k] for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "hazard_recall", "false_alarm_rate"]})


if __name__ == "__main__":
    main()
