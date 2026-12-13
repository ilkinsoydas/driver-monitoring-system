"""13–15 için ortak geliştirme verisi ve deneyler."""
import hashlib
import io
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

import efficientnet_mediapipe as engine
import mediapipe_only as ref
import mediapipe_durations as dur
from mediapipe_blink import blink_counts
from baseline_data import digest, FOLD_IDS
from baseline_reports import scores, write_json
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

read = ref.read_json
VERSION = "23bb065ee59edd7cd30312bb9c78a2085910d9d9c86383f72275907e5ed6f1a4"
RUN = {13: "mediapipe_eye_only_stacked_h64_v1",
       14: "mediapipe_relative_ear_stacked_h64_v1",
       15: "mediapipe_eye_statistics_xgboost_v1"}
PARAM = dict(objective="binary:logistic", n_estimators=1000, max_depth=3,
             learning_rate=.03, subsample=.8, colsample_bytree=.8, min_child_weight=5,
             reg_alpha=.1, reg_lambda=1., random_state=42, tree_method="hist",
             eval_metric="logloss", early_stopping_rounds=50)


def check(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def relative(e, ok):
    x = e[ok]
    p = float(np.percentile(x, 90)) if len(x) else 0.
    reason = "10 kareden az" if len(x) < 10 else "küçük p90" if p <= 1e-6 else ""
    r = np.zeros_like(e, dtype=float)
    r[ok] = 1. if reason else x / p
    check(np.isfinite(r).all(), "Göreli EAR sonlu değil")
    return r, reason


def load(project, metadata):
    base = project/"outputs/cnn_lstm"
    root = base/"mediapipe_only_stacked_lstm"/ref.RUN_ID
    audit = engine.SplitAudit(metadata)
    ids = [r["video_id"] for f in FOLD_IDS for r in audit.plans[f][1]]
    check(len(ids) == len(set(ids)) == 1639 and set(ids) == audit.eligible
          and all(audit.rows[v]["split"] == "train_val" for v in ids), "Geliştirme kapsamı")
    saved = [read(root/f"fold_{f}/config.json") for f in FOLD_IDS]
    cfg = saved[0]["protocol"]["config"]
    requested = dict(variant="stacked_lstm", num_layers=2, hidden_size=64, dropout=.30,
                     batch_size=32, epochs=50, patience=25, learning_rate=.001,
                     weight_decay=.0001, threshold=.5, seed=42, optimizer="AdamW")
    actual = cfg | {"optimizer": saved[0]["protocol"]["optimizer"]}
    print("07 kayıtlı ayarları", actual)
    print("Farklar (istenen, kullanılan)", {k:(v,actual[k]) for k,v in requested.items()
                                           if actual[k] != v} or "yok")
    for f, c in enumerate(saved):
        ref.fold_result(root, f, audit)
        check(c["protocol"]["config"] == cfg and c["protocol"]["optimizer"] == "AdamW"
              and c["protocol"]["loss"] == "BCEWithLogitsLoss" and cfg["input_size"] == 3,
              f"07 protokolü uyumsuz, fold {f}")
    timing = read(dur.TIMING)
    check(set(ids) == set(timing), "Zaman kayıtları uyuşmuyor")
    cache = FeatureCache.open(base/"mediapipe_vanilla_lstm/feature_cache", VERSION)
    data, hashes, fallback = {}, [], []
    for v in tqdm(sorted(ids), desc="07 cache → RAM"):
        buf = cache.path(v).read_bytes()
        hashes.append((v, hashlib.sha256(buf).hexdigest()))
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            t, e, ok = z["time_s"], z["ear_mean"], z["landmark_ok"]
            dt = dur.check_timing(v, timing[v], t, z["frame"], z["source_sha"].item(),
                                  cache.spec["recipe"]["fps"])
            check(z["version"].item() == VERSION and np.array_equal(z["video_id"], np.repeat(v,100))
                  and ok.dtype == bool and e.shape == ok.shape == (100,)
                  and np.isfinite(e[ok]).all() and np.isnan(e[~ok]).all(), v)
        r, reason = relative(e, ok)
        data[v] = (e, ok, t, dt, r, reason)
        if reason:
            fallback.append(dict(video_id=v, valid=int(ok.sum()), reason=reason))
    sig = digest([audit.signature, VERSION, ref.REFERENCE_ID, hashes])
    for f, c in enumerate(saved):
        check(c["data"] == sig, f"07 cache özeti farklı, fold {f}")
        x = training_values(audit.plans[f][0], data)
        s = c["feature_scaler"]
        check(len(x) == s["training_valid_frames"] and np.allclose(
            [x.mean(), x.std() or 1], [s["mean"][0], s["std"][0]], rtol=1e-4), f"EAR scaler {f}")
    out = base/"eye_feature_experiments"
    out.mkdir(parents=True, exist_ok=True)
    issues = pd.DataFrame(fallback, columns=["video_id","valid","reason"])
    write_csv(out/"fallback.csv", issues)
    print("Klip", len(data), "Nötr referans kullanılan", len(issues), issues.reason.value_counts().to_dict())
    code = {p.name:file_sha(p) for p in Path(__file__).parent.glob("*.py")}
    return SimpleNamespace(plans=audit.plans, data=data, root=root, out=out, cfg=cfg,
                           signature=digest([sig, timing, cfg, code]))


def training_values(rows, data):
    return np.concatenate([e[ok] for e,ok,*_ in (data[row["video_id"]] for row in rows)])


@dataclass(frozen=True, kw_only=True)
class EyeOnly(engine.LandmarkConfig):
    expected_width = 2

    def extend_sequences(self, train, validation, features):
        for part in (train, validation):
            for v, x in part.landmarks.items():
                part.landmarks[v] = x[:, [0,2]].contiguous()
        return {"channels": ["ear_mean", "landmark_ok"]}


def sequences(data, n):
    features = {}
    for v,(e,ok,t,dt,r,reason) in data.items():
        # Ortak scaler iki sütun bekler. 13'te sabit sütun modele ulaşmaz.
        raw = np.column_stack((e, r if n == 14 else np.zeros_like(e))).astype(e.dtype)
        features[v] = ((raw,ok), v, 0.)
    return features


def recurrent(ctx, n, device):
    root = ctx.out/RUN[n]
    root.mkdir(parents=True,exist_ok=True)
    cfg = (EyeOnly if n == 13 else engine.LandmarkConfig)(**(ctx.cfg | {"input_size": n-11}))
    plan = dict(run_id=root.name, data=ctx.signature, config=asdict(cfg), folds=list(FOLD_IDS))
    if (root/"plan.json").exists():
        check(read(root/"plan.json") == plan, root)
    else:
        write_json(root/"plan.json",plan)
    check(not cfg.amp or device.type == "cuda", "07 AMP için GPU gerekli")
    features = sequences(ctx.data, n)
    for f in FOLD_IDS:
        folder = root/f"fold_{f}"
        checkpoint = folder/"resume_checkpoint.pt"
        # İlk atomik kayıt öncesinde kesilen boş başlangıcı koruyarak yeniden başlat.
        if not checkpoint.exists() and (root/f"started_{f}.json").exists():
            if folder.exists():
                check(all(p.name in ("config.json","config.tmp") or p.name.endswith(".partial")
                          for p in folder.iterdir()), folder)
                folder.rename(root/f"initial_{f}_{time.time_ns()}")
            (root/f"started_{f}.json").rename(root/f"initial_marker_{f}_{time.time_ns()}.json")
        def log(row):
            prefix = f"{n} · Fold {f}"
            if isinstance(row, str):
                print(prefix, row, flush=True)
                return
            p = torch.load(checkpoint, map_location="cpu", weights_only=False)["progress"]
            fp = p["result"]["confusion_matrix"][0][1]
            print(f"{prefix} · Epok {row['epoch']:02} · Eğitim {row['train_loss']:.4f} "
                  f"Doğrulama {row['val_loss']:.4f} · Makro F1 {row['val_macro_f1']:.4f} "
                  f"Recall {row['val_recall']:.4f} FN {row['val_false_negative_count']} FP {fp} "
                  f"· {row['seconds']:.1f} sn · Sabır {p['counter']}/{cfg.patience}", flush=True)
        print(n, "Fold", f, flush=True)
        engine.train_fold(ctx, None, features, cfg, device, root, f, log)


def lengths(mask, t, dt):
    edges = np.diff(np.r_[0, mask, 0])
    return t[np.flatnonzero(edges == -1)-1] + dt - t[np.flatnonzero(edges == 1)]


def statistics(sample, threshold):
    e, ok, t, dt, r, reason = sample
    x = e[ok].astype(float)
    missing = np.nan
    def reduce(a, fn):
        return float(fn(a)) if len(a) else missing
    def summary(a):
        return dict(mean=reduce(a,np.mean), std=reduce(a,np.std), min=reduce(a,np.min),
                    median=reduce(a,np.median), **{f"p{q}":reduce(a,lambda b: np.percentile(b,q))
                                                   for q in (5,10)})
    a = summary(x)
    a.update(max=reduce(x,np.max), **{f"p{q}":reduce(x,lambda b: np.percentile(b,q))
                                     for q in (25,75,90,95)})
    a.update(iqr=a["p75"]-a["p25"], range=a["max"]-a["min"],
             cv=a["std"]/a["mean"] if a["mean"] > 1e-9 else missing)
    out = {"ear_"+k:v for k,v in a.items()}
    # 08: katı eşik, ilk kapalı örnek dahil.
    closed = ok & (e < threshold)
    runs = lengths(closed,t,dt)
    out.update(eye_closed_ratio=reduce(closed[ok],np.mean),
               eye_closed_total_seconds=runs.sum() if len(x) else missing,
               eye_closed_longest_seconds=runs.max(initial=0) if len(x) else missing,
               eye_closed_mean_duration=reduce(runs,np.mean),
               eye_closed_event_count=len(runs) if len(x) else missing)
    for ms in (300,500,1000,2000):
        out[f"closed_ge_{ms}ms"] = (runs >= ms/1000-1e-8).sum() if len(x) else missing
    counts, events = blink_counts(e,ok,t,dt,2.,.20,.24,.40)
    ends = np.flatnonzero(events)
    durations, gaps = [], []
    for j in ends:
        i = j-1
        while i >= 0 and ok[i] and e[i] < .24:
            i -= 1
        start = i+1+np.flatnonzero(e[i+1:j] <= .20)[0]
        durations.append(t[j]-t[start])
    for i,j in zip(ends,ends[1:]):
        if ok[i:j+1].all():
            gaps.append(t[j]-t[i])
    out.update(blink_count=len(ends) if len(x) else missing,
               blink_mean_seconds=reduce(durations,np.mean), blink_max_seconds=reduce(durations,np.max),
               blink_interval_seconds=reduce(gaps,np.mean),
               blink_max_2s=counts.max() if len(x) else missing,
               blink_hz=len(ends)/(len(x)*dt) if len(x) else missing)
    z = r[ok] if not reason else np.array([])
    out.update({"relative_"+k:v for k,v in summary(z).items()})
    for q in (50,60,70):
        out[f"relative_lt_{q}"] = reduce(z < q/100,np.mean)
    out["relative_longest_seconds"] = lengths(ok & (r < .60),t,dt).max(initial=0) if len(z) else missing
    pairs = ok[1:] & ok[:-1]
    delta = np.diff(e)[pairs]
    speed = delta/np.diff(t)[pairs]
    out.update(diff_std=reduce(delta,np.std), mean_abs_diff=reduce(abs(delta),np.mean),
               closing_speed=reduce(np.maximum(-speed,0),np.max),
               opening_speed=reduce(np.maximum(speed,0),np.max), landmark_ratio=ok.mean())
    check(len(out) == 44 and not np.isinf(list(out.values())).any(), "Özellik sayısı veya Inf")
    return out


def inner_split(rows):
    drivers = np.array([a["driver_id"] for a in rows])
    for i,j in GroupShuffleSplit(100, test_size=.2, random_state=42).split(rows, groups=drivers):
        parts = [[rows[k] for k in ix] for ix in (i,j)]
        if all({r["true_label"] for r in p} == {0,1} for p in parts):
            return parts
    raise ValueError("İki sınıflı iç sürücü ayrımı bulunamadı")


def matrix(rows, data, threshold):
    return pd.DataFrame([statistics(data[r["video_id"]],threshold) for r in rows])


def labels(rows):
    return np.array([r["true_label"] for r in rows])


def trees(ctx):
    root = ctx.out/RUN[15]
    for f in FOLD_IDS:
        folder = root/f"fold_{f}"
        folder.mkdir(parents=True,exist_ok=True)
        train, val = ctx.plans[f]
        fit, stop = inner_split(train)
        groups = lambda rows: sorted({r["driver_id"] for r in rows})
        check(not set(groups(train)) & set(groups(val)) and not set(groups(fit)) & set(groups(stop)), f)
        q = lambda rows: float(np.quantile(training_values(rows,ctx.data),.20))
        identity = dict(run_id=root.name, fold=f, data=ctx.signature, split=digest([train,val]),
                        params=PARAM, version=xgb.__version__, inner_validation=groups(stop),
                        inner_ear=q(fit), ear=q(train), threshold=ctx.cfg["threshold"])
        path = folder/"config.json"
        done = folder/"complete.json"
        if path.exists():
            check(read(path) == identity, path)
        else:
            check(not done.exists(), path)
            write_json(path,identity)
        if done.exists():
            print("15 tamamlanan fold atlandı", f)
            continue
        print("15 · Fold", f, "iç doğrulama", groups(stop), flush=True)
        a,b = [matrix(rows,ctx.data,identity["inner_ear"]) for rows in (fit,stop)]
        y = labels(fit)
        started = time.perf_counter()
        selection = xgb.XGBClassifier(**PARAM)
        selection.fit(a,y,eval_set=[(a,y),(b,labels(stop))],verbose=25)
        elapsed = time.perf_counter()-started
        best = int(selection.best_iteration)
        history = selection.evals_result()
        write_csv(folder/"training_history.csv",dict(
            iteration=range(len(history["validation_0"]["logloss"])),
            train_loss=history["validation_0"]["logloss"],val_loss=history["validation_1"]["logloss"]))
        X,V = [matrix(rows,ctx.data,identity["ear"]) for rows in (train,val)]
        dup = [(k,l) for i,k in enumerate(X) for l in X.columns[:i] if X[k].equals(X[l])]
        print("Eğitimde birebir eşleşen sütunlar", dup or "yok", "Eksik değerler", int(X.isna().sum().sum()))
        write_json(folder/"duplicates.json",dup)
        model = xgb.XGBClassifier(**(PARAM | dict(n_estimators=best+1,early_stopping_rounds=None)))
        started = time.perf_counter()
        model.fit(X,labels(train))
        elapsed += time.perf_counter()-started
        tmp = folder/"partial.ubj"
        model.save_model(tmp)
        tmp.replace(folder/"best_model.ubj")
        p = model.predict_proba(V)[:,1]
        pred = pd.DataFrame(val).assign(drowsiness_probability=p.astype(float),
                                        predicted_label=(p.astype(float)>=identity["threshold"]).astype(int))
        write_csv(folder/"validation_predictions.csv",pred)
        write_json(folder/"validation_metrics.json",scores(pred) | dict(best_iteration=best,seconds=elapsed))
        booster = model.get_booster()
        shap = booster.predict(xgb.DMatrix(V),pred_contribs=True)[:,:-1]
        check(np.isfinite(shap).all(), "SHAP")
        gain = booster.get_score(importance_type="gain")
        write_csv(folder/"importance.csv",dict(feature=X.columns,gain=[gain.get(k,0) for k in X],
                                              shap_sum=np.abs(shap).sum(0)))
        write_csv(folder/"validation_features.csv", V.assign(video_id=[r["video_id"] for r in val]))
        print(f"15 · Fold {f} · best_iteration {best} · {best+1} ağaç · {elapsed:.2f} sn")
        write_json(done,dict(best_iteration=best))


def figure(fig, path):
    fig.tight_layout()
    tmp = path.with_suffix(".partial")
    fig.savefig(tmp,format="png",dpi=150,bbox_inches="tight")
    tmp.replace(path)
    plt.show()
    plt.close(fig)


def metrics(df):
    s = scores(df)
    return {k:s[k] for k in ("macro_f1","accuracy","precision","recall","specificity","f1","roc_auc")} | {
        "FN":s["confusion_matrix"][1][0],"FP":s["confusion_matrix"][0][1]}


def show_table(df):
    print(df.round(4).to_string(index=False))


def confusion(ax, df, name):
    ConfusionMatrixDisplay(np.array(scores(df)["confusion_matrix"]),
                           display_labels=["Uyanık","Uykulu"]).plot(ax=ax,colorbar=False,cmap="Blues")
    ax.set(title=name,xlabel="Tahmin",ylabel="Gerçek")


def report(ctx,n):
    root = ctx.root if n == 7 else ctx.out/RUN[n]
    out = ctx.out/"07" if n == 7 else root
    out.mkdir(parents=True,exist_ok=True)
    rows, frames, curves, importance = [], [], [], []
    tree = n == 15
    for f in FOLD_IDS:
        d = root/f"fold_{f}"
        check((d/"complete.json").exists(), d)
        c = read(d/"config.json")
        check(c["split"] == digest(ctx.plans[f]) and c["run_id"] == root.name and c["fold"] == f
              and (n == 7 or c["data"] == ctx.signature),d)
        df = pd.read_csv(d/"validation_predictions.csv",float_precision="round_trip")
        keys = ["video_id","driver_id","true_label"]
        check(df[keys].sort_values("video_id").to_dict("records") ==
              sorted(ctx.plans[f][1],key=lambda a:a["video_id"]), d)
        p = df.drowsiness_probability
        check(p.between(0,1).all() and (df.predicted_label == (p>=ctx.cfg["threshold"])).all(),d)
        s = read(d/"validation_metrics.json")
        check(scores(df)["confusion_matrix"] == s["confusion_matrix"] and
              np.isclose(metrics(df)["macro_f1"],s["macro_f1"]),d)
        h = pd.read_csv(d/"training_history.csv")
        curves.append(h)
        if tree:
            importance.append(pd.read_csv(d/"importance.csv"))
        key = "best_iteration" if tree else "best_epoch"
        model = d/("best_model.ubj" if tree else "best_model.pt")
        rows.append(dict(fold=f, **{key:s[key]}, **metrics(df),
                         seconds=s["seconds"] if tree else h.seconds.sum(), KiB=model.stat().st_size/1024))
        frames.append(df.assign(fold=f))
    table = pd.DataFrame(rows)
    full = pd.concat(frames,ignore_index=True)
    check(full.video_id.is_unique, "OOF tekrarı")
    write_csv(out/"fold_metrics.csv",table)
    write_csv(out/"oof_predictions.csv",full.rename(columns={"predicted_label":"prediction",
              "drowsiness_probability":"probability"})[
              ["video_id","driver_id","fold","true_label","probability","prediction"]])
    show_table(table)
    summary = dict(model=f"{n:02}",fold_F1=f"{table.macro_f1.mean():.4f} ± {table.macro_f1.std(ddof=1):.4f}",
                   **metrics(full),seconds=table.seconds.sum(),mean_KiB=table.KiB.mean())
    show_table(pd.DataFrame([summary]))
    fig,axes = plt.subplots(2,2,figsize=(10,6))
    for i,(ax,h) in enumerate(zip(axes.flat,curves)):
        ax.plot(h.iloc[:,0],h.train_loss,label="Eğitim")
        ax.plot(h.iloc[:,0],h.val_loss,label="İç doğrulama" if tree else "Doğrulama")
        ax.axvline(rows[i][key],ls=":",color="grey")
        ax.set(title=f"{n:02} · Fold {i}",xlabel="İterasyon" if tree else "Epok",ylabel="Log loss")
        ax.legend()
    figure(fig,out/"loss.png")
    fig,ax = plt.subplots(figsize=(4,3))
    confusion(ax,full,f"{n:02} · OOF")
    figure(fig,out/"confusion.png")
    if tree:
        imp = pd.concat(importance).groupby("feature").sum()
        imp["gain"] /= len(importance)
        imp["mean_abs_SHAP"] = imp.pop("shap_sum")/len(full)
        write_csv(out/"importance.csv",imp.reset_index())
        fig,axes = plt.subplots(1,2,figsize=(14,7))
        for ax,k in zip(axes,imp):
            imp[k].nlargest(20).sort_values().plot.barh(ax=ax,title=k)
        figure(fig,out/"gain_shap.png")
    return summary,full


def compare(ctx,results):
    table = pd.DataFrame([s for s,_ in results.values()])
    show_table(table)
    write_csv(ctx.out/"comparison.csv",table)
    fig,axes = plt.subplots(2,2,figsize=(9,7))
    drivers = []
    for ax in axes.flat:
        ax.set_visible(False)
    for ax,(s,df) in zip(axes.flat,results.values()):
        ax.set_visible(True)
        confusion(ax,df,s["model"])
        for driver,g in df.groupby("driver_id"):
            drivers.append(dict(driver_id=driver,model=s["model"],clips=len(g),
                                predicted_positive=g.predicted_label.mean(),**metrics(g)))
    figure(fig,ctx.out/"confusions.png")
    drivers = pd.DataFrame(drivers)
    heat = drivers.pivot(index="driver_id",columns="model",values="macro_f1")
    drivers["delta_07"] = drivers.macro_f1-drivers.driver_id.map(heat["07"])
    write_csv(ctx.out/"drivers.csv",drivers)
    show_table(drivers[drivers.driver_id.isin(["S06","S10"])].sort_values(["driver_id","model"]))
    fig,ax = plt.subplots(figsize=(6,max(4,.42*len(heat))))
    ax.imshow(heat,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set(xticks=range(len(heat.columns)),xticklabels=heat.columns,
           yticks=range(len(heat)),yticklabels=heat.index,title="Sürücü bazında Makro F1")
    for (i,j),v in np.ndenumerate(heat.values):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.55 else "black")
    figure(fig,ctx.out/"drivers.png")

