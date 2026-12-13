"""16 • 07'nin üç kanalına 14'ün göreli EAR kanalını ekler."""
from dataclasses import dataclass, asdict
from types import SimpleNamespace
from pathlib import Path
import hashlib
import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import eye_experiments as eye
from eye_experiments import (check, read, ref, dur, engine, digest, file_sha, FOLD_IDS,
                             write_csv, write_json, scores, figure, show_table)

RUN_ID = "mediapipe_ear_mar_relative_ear_stacked_h64_v1"
CHANNELS = ["ear_mean", "mar", "landmark_ok", "relative_ear"]
KEY = ["video_id", "driver_id", "fold", "true_label"]


class Features(dict):
    def __init__(self):
        super().__init__()
        self.relative = {}
        self.issues = []

    def add(self, video, raw, ok, checksum, seconds):
        check(raw.shape == (100,2) and ok.shape == (100,) and ok.dtype == bool
              and np.isfinite(raw[ok]).all() and np.isnan(raw[~ok]).all()
              and np.isfinite(seconds) and seconds >= 0, video)
        ratio, reason = eye.relative(raw[:,0], ok)
        self.relative[video] = ratio.astype(raw.dtype)
        check(np.isfinite(self.relative[video]).all(), video)
        if reason:
            self.issues.append(dict(video_id=video, valid=int(ok.sum()), reason=reason))
        self[video] = ((raw,ok),checksum,seconds)


@dataclass(frozen=True, kw_only=True)
class Config(engine.LandmarkConfig):
    expected_width = 4
    input_size: int = 4

    def extend_sequences(self, train, validation, features):
        values = np.concatenate([features.relative[v][features[v][0][1]]
                                 for v in train.landmarks])
        mu, sd = float(values.mean()), float(values.std()) or 1.
        for part in (train, validation):
            for v,x in part.landmarks.items():
                mask = features[v][0][1]
                extra = np.zeros((100,1),dtype=np.float32)
                extra[mask,0] = (features.relative[v][mask]-mu)/sd
                check(np.isfinite(extra).all(),v)
                part.landmarks[v] = torch.cat((x,torch.from_numpy(extra)),dim=1)
        return dict(channels=CHANNELS, relative_scaler=dict(mean=mu,std=sd,frames=len(values)))


def setup(project, metadata):
    base = project/"outputs/cnn_lstm"
    roots = {"07":base/"mediapipe_only_stacked_lstm"/ref.RUN_ID,
             "13":base/"eye_feature_experiments"/eye.RUN[13],
             "14":base/"eye_feature_experiments"/eye.RUN[14],
             "16":base/"mediapipe_relative_ear_mar_stacked_lstm"/RUN_ID}
    audit = engine.SplitAudit(metadata)
    ids = [r["video_id"] for f in FOLD_IDS for r in audit.plans[f][1]]
    check(len(ids)==len(set(ids))==1639 and set(ids)==audit.eligible and
          all(audit.rows[v]["split"]=="train_val" for v in ids), "Geliştirme kümesi farklı")
    saved = [read(roots["07"]/f"fold_{f}/config.json") for f in FOLD_IDS]
    params = saved[0]["protocol"]["config"]
    expected = dict(input_size=3,variant="stacked_lstm",hidden_size=64,num_layers=2,
                    dropout=.30,batch_size=32,epochs=50,patience=25,learning_rate=.001,
                    weight_decay=.0001,threshold=.50,grad_clip=1.,seed=42,amp=False,
                    optimizer="AdamW",loss="BCEWithLogitsLoss")
    actual = params | {k:saved[0]["protocol"][k] for k in ("optimizer","loss")}
    diff = {k:[v,actual[k]] for k,v in expected.items() if actual[k]!=v}
    print("07 farkları (beklenen, kayıtlı)",diff or "yok")
    for f,c in enumerate(saved):
        check(c["run_id"]==ref.RUN_ID and c["fold"]==f and c["split"]==digest(audit.plans[f])
              and c["protocol"]["config"]==params and params["input_size"]==3
              and c["protocol"]["optimizer"]=="AdamW" and c["protocol"]["loss"]=="BCEWithLogitsLoss",
              f"07 protokol veya ayrım uyumsuzluğu, fold {f}")
    cfg = Config(**(params | {"input_size":4}))
    print("16",RUN_ID,asdict(cfg),"AdamW • BCEWithLogitsLoss")
    return SimpleNamespace(base=base,roots=roots,out=roots["16"],saved=saved,cfg=cfg,
                           plans=audit.plans,audit=audit,diff=diff)


def load(ctx):
    cache = eye.FeatureCache.open(ctx.base/"mediapipe_vanilla_lstm/feature_cache",eye.VERSION)
    timing = read(dur.TIMING)
    check(set(timing)==ctx.audit.eligible,"Zaman kayıtları farklı")
    features = Features()
    for v in tqdm(sorted(ctx.audit.eligible),desc="07 → RAM"):
        buf = cache.path(v).read_bytes()
        with np.load(io.BytesIO(buf),allow_pickle=False) as z:
            dur.check_timing(v,timing[v],z["time_s"],z["frame"],z["source_sha"].item(),
                             cache.spec["recipe"]["fps"])
            check(z["version"].item()==eye.VERSION and np.array_equal(z["video_id"],np.repeat(v,100)),v)
            features.add(v,np.column_stack((z["ear_mean"],z["mar"])),z["landmark_ok"],
                         hashlib.sha256(buf).hexdigest(),float(z["extraction_seconds"].item()))
    sig = digest([ctx.audit.signature,eye.VERSION,ref.REFERENCE_ID,
                  [(v,item[1]) for v,item in features.items()]])
    for f,c in enumerate(ctx.saved):
        check(sig==c["data"],f"07 veri özeti farklı, fold {f}")
        x = np.concatenate([raw[ok] for raw,ok in
                            (features[r["video_id"]][0] for r in ctx.plans[f][0])])
        s = c["feature_scaler"]
        sd = x.std(0)
        check(len(x)==s["training_valid_frames"] and np.allclose(x.mean(0),s["mean"])
              and np.allclose(np.where(sd>0,sd,1),s["std"]),f"07 ölçekleri farklı, fold {f}")
    ctx.features = features
    ctx.signature = digest([sig,CHANNELS,file_sha(__file__),file_sha(eye.__file__)])
    plan = dict(run_id=RUN_ID,channels=CHANNELS,config=asdict(ctx.cfg),data=ctx.signature,
                cache=eye.VERSION,source_07=sig,differences=ctx.diff,optimizer="AdamW",
                loss="BCEWithLogitsLoss",selection="val_macro_f1",folds=list(FOLD_IDS))
    ctx.out.mkdir(exist_ok=True,parents=True)
    path = ctx.out/"config.json"
    if path.exists():
        check(read(path)==plan,"16 kayıtlı deney ayarları veya verisi değişmiş")
    else:
        write_json(path,plan)
    issues = pd.DataFrame(features.issues,columns=["video_id","valid","reason"])
    write_csv(ctx.out/"fallback.csv",issues)
    print(len(features),"klip • nötr oran kullanılan",len(issues),issues.reason.value_counts().to_dict())


def distributions(ctx):
    x = np.concatenate([np.column_stack((raw,ok,ctx.features.relative[v]))
                        for v,((raw,ok),_,_) in ctx.features.items()])
    x[x[:,2]==0,3] = np.nan
    table = pd.DataFrame(x,columns=CHANNELS).describe(percentiles=[.1,.5,.9]).T.reset_index()
    show_table(table)
    write_csv(ctx.out/"feature_summary.csv",table)
    fig,axes = plt.subplots(2,2,figsize=(10,5))
    for i,ax in enumerate(axes.flat):
        ax.hist(x[np.isfinite(x[:,i]),i],bins=2 if i==2 else 50,color="#147b83")
        ax.set(title=CHANNELS[i],ylabel="Kare")
    figure(fig,ctx.out/"distributions.png")


def train(ctx,device):
    check(not ctx.cfg.amp or device.type=="cuda","07 AMP için CUDA gerekli")
    print("Fold | Epoch | Train Loss | Val Loss | Macro F1 | Recall | FN | FP | Süre | Patience")
    for f in FOLD_IDS:
        folder = ctx.out/f"fold_{f}"
        marker = ctx.out/f"started_{f}.json"
        last = folder/"resume_checkpoint.pt"
        if marker.exists() and not last.exists():
            # İlk atomik kayıt öncesi kesinti. Mevcut eğitim çıktısını asla sıfırlama.
            if folder.exists():
                check(all(p.name in ("config.json","config.tmp") or p.name.endswith(".partial")
                          for p in folder.iterdir()),folder)
                folder.rename(ctx.out/f"initial_{f}_{time.time_ns()}")
            marker.rename(ctx.out/f"initial_marker_{f}_{time.time_ns()}.json")
        def log(row):
            if isinstance(row,str):
                print(f"Fold {f} • {row}",flush=True)
                return
            progress = torch.load(last,map_location="cpu",weights_only=False)["progress"]
            fp = progress["result"]["confusion_matrix"][0][1]
            print(f"{f} | {row['epoch']:02} | {row['train_loss']:.5f} | {row['val_loss']:.5f} | "
                  f"{row['val_macro_f1']:.4f} | {row['val_recall']:.4f} | "
                  f"{row['val_false_negative_count']} | {fp} | {row['seconds']:.1f} sn | "
                  f"{progress['counter']}/{ctx.cfg.patience}",flush=True)
        engine.train_fold(ctx,None,ctx.features,ctx.cfg,device,ctx.out,f,log)


def metric(df):
    s = scores(df)
    (tn,fp),(fn,tp) = s["confusion_matrix"]
    return {k:s[k] for k in ("accuracy","macro_f1","precision","recall","specificity","f1","roc_auc")} | {
        "TP":tp,"TN":tn,"FP":fp,"FN":fn}


def collect(ctx,name):
    root = ctx.roots[name]
    frames,rows,history = [],[],[]
    for f in FOLD_IDS:
        d = root/f"fold_{f}"
        c = read(d/"config.json")
        cfg = c["protocol"]["config"]
        check(c["fold"]==f and c["run_id"]==root.name and c["split"]==digest(ctx.plans[f])
              and cfg==asdict(ctx.cfg) | {"input_size":{"07":3,"13":2,"14":3,"16":4}[name]},d)
        if name=="16":
            check(c["data"]==ctx.signature,d)
        df = pd.read_csv(d/"validation_predictions.csv",float_precision="round_trip").assign(fold=f)
        expected = pd.DataFrame(ctx.plans[f][1]).assign(fold=f)
        check(df[KEY].sort_values("video_id").to_dict("records")==
              expected[KEY].sort_values("video_id").to_dict("records"),d)
        p = df.drowsiness_probability
        check(p.between(0,1).all() and (df.predicted_label==(p>=cfg["threshold"])).all(),d)
        h = pd.read_csv(d/"training_history.csv",float_precision="round_trip").assign(fold=f)
        s = read(d/"validation_metrics.json")
        b = h.loc[h.val_macro_f1.idxmax()]
        check(len(h)==read(d/"complete.json")["epochs"] and b.epoch==s["best_epoch"]
              and np.isclose(b.val_macro_f1,s["macro_f1"]) and np.isclose(scores(df)["macro_f1"],s["macro_f1"])
              and scores(df)["confusion_matrix"]==s["confusion_matrix"],d)
        rows.append(dict(fold=f,best_epoch=int(b.epoch),train_loss=b.train_loss,val_loss=b.val_loss,
                         **metric(df),seconds=h.seconds.sum(),epoch_seconds=h.seconds.mean()))
        frames.append(df)
        history.append(h)
    full = pd.concat(frames,ignore_index=True)
    check(full.video_id.is_unique,root)
    return full,pd.DataFrame(rows),pd.concat(history,ignore_index=True)


def report(ctx):
    full,table,h = collect(ctx,"16")
    show_table(table)
    print(f"Makro F1 {table.macro_f1.mean():.4f} ± {table.macro_f1.std(ddof=1):.4f}")
    write_csv(ctx.out/"fold_results.csv",table)
    write_csv(ctx.out/"training_history.csv",h)
    oof = full[KEY+["drowsiness_probability","predicted_label"]].copy()
    oof["probability"] = oof.drowsiness_probability
    oof["prediction"] = oof.predicted_label
    write_csv(ctx.out/"oof_predictions.csv",oof)
    fig,axes = plt.subplots(2,2,figsize=(10,6))
    for f,ax in enumerate(axes.flat):
        part = h[h.fold==f]
        ax.plot(part.epoch,part.train_loss,label="Eğitim")
        ax.plot(part.epoch,part.val_loss,label="Doğrulama")
        ax.axvline(table.loc[f,"best_epoch"],ls="--",color="#333333",label="En iyi epok")
        ax.set(title=f"Fold {f}",xlabel="Epok",ylabel="Kayıp")
        ax.legend()
    figure(fig,ctx.out/"loss_curves.png")
    fig,ax = plt.subplots(figsize=(4,4))
    eye.confusion(ax,full,"16 • Birleşik")
    figure(fig,ctx.out/"confusion_matrix.png")
    return full,table


def compare(ctx,current):
    results = {n:collect(ctx,n)[:2] for n in ("07","13","14")}
    results["16"] = current
    rows,drivers = [],[]
    fig,axes = plt.subplots(2,2,figsize=(9,8))
    for ax,(n,(df,t)) in zip(axes.flat,results.items()):
        eye.confusion(ax,df,n)
        by = [dict(model=n,driver_id=k,clips=len(g),positive_rate=g.predicted_label.mean(),
                   **metric(g)) for k,g in df.groupby("driver_id")]
        drivers.extend(by)
        m = metric(df)
        rows.append(dict(model=n,fold_mean=t.macro_f1.mean(),fold_sd=t.macro_f1.std(ddof=1),
                         pooled_macro_f1=m.pop("macro_f1"),
                         driver_mean=np.mean([r["macro_f1"] for r in by]),**m))
    figure(fig,ctx.out/"comparison_confusions.png")
    table = pd.DataFrame(rows)
    delta = (table.set_index("model").loc["16"]-table.set_index("model").loc["07"]).to_frame("16-07")
    show_table(table)
    show_table(delta.reset_index())
    write_csv(ctx.out/"model_comparison.csv",table)
    write_csv(ctx.out/"delta_16_07.csv",delta.reset_index())
    return results,pd.DataFrame(drivers),table,delta["16-07"]


def bootstrap(drivers):
    # Aynı sürücü ağırlıkları ile her iki modelin birleşik karışıklık sayılarını yeniden kur.
    a,b = [drivers[drivers.model==n].set_index("driver_id").sort_index() for n in ("07","16")]
    check(a.index.equals(b.index),"Sürücü eşleşmesi")
    weights = np.random.default_rng(42).multinomial(len(a),np.full(len(a),1/len(a)),size=10000)
    def f1(part):
        tp,tn,fp,fn = (weights @ part[["TP","TN","FP","FN"]].to_numpy()).T
        def term(x):
            den = 2*x+fp+fn
            return np.divide(x,den,out=np.zeros(len(x)),where=den>0)
        return term(tp)+term(tn)
    return np.percentile(f1(b)-f1(a),[2.5,97.5])


def analyze(ctx,comparison):
    results,drivers,table,delta = comparison
    write_csv(ctx.out/"driver_metrics.csv",drivers)
    focus = drivers[drivers.driver_id.isin(["S06","S10"])].sort_values(["driver_id","model"])
    show_table(focus)
    fig,axes = plt.subplots(2,2,figsize=(11,max(8,drivers.driver_id.nunique()*.78)))
    for ax,k,title in zip(axes.flat,["macro_f1","accuracy","recall","specificity"],
                           ["Makro F1","Doğruluk","Uykululuk duyarlılığı","Özgüllük"]):
        heat = drivers.pivot(index="driver_id",columns="model",values=k).astype(float)
        ax.imshow(heat,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(4),xticklabels=heat.columns,yticks=range(len(heat)),
               yticklabels=heat.index,title=title)
        for (i,j),v in np.ndenumerate(heat.values):
            ax.text(j,i,f"{v:.3f}" if np.isfinite(v) else "—",ha="center",va="center",
                    color="white" if v>.55 else "black")
    figure(fig,ctx.out/"driver_heatmap.png")
    changes = {}
    for k in ("macro_f1","FN","FP"):
        h = drivers.pivot(index="driver_id",columns="model",values=k)
        changes.update({k+"_07":h["07"],k+"_16":h["16"],k+"_delta":h["16"]-h["07"]})
    change = pd.DataFrame(changes).reset_index()
    show_table(change)
    write_csv(ctx.out/"driver_changes.csv",change)
    paired = results["07"][0].merge(results["16"][0],on=KEY,validate="one_to_one",
                                     suffixes=("_07","_16"),how="outer",indicator=True)
    check((paired._merge=="both").all(),"OOF klipleri uyuşmuyor")
    a = paired.predicted_label_07==paired.true_label
    b = paired.predicted_label_16==paired.true_label
    names = ["07 doğru, 16 yanlış","07 yanlış, 16 doğru","İkisi doğru","İkisi yanlış"]
    paired["durum"] = np.select([a&~b,~a&b,a&b],names[:3],default=names[3])
    write_csv(ctx.out/"paired_predictions.csv",paired.drop(columns="_merge"))
    counts = paired.durum.value_counts().reindex(names,fill_value=0)
    lo,hi = bootstrap(drivers)
    print(counts.to_string(),f"\n%95 güven aralığı [{lo:+.4f}, {hi:+.4f}]")
    return change,counts,lo,hi,focus


def summary(ctx,comparison,analysis):
    _,_,table,d = comparison
    change,counts,lo,hi,focus = analysis
    diff = change.macro_f1_delta.round(12)
    m = table.set_index("model").loc["16"]
    lines = ["16 • EAR, MAR, landmark_ok ve göreli EAR",
             f"{len(ctx.features)} geliştirme klibi. Nötr oran kullanılan klip sayısı {len(ctx.features.issues)}.",
             f"Makro F1 fold ortalaması {m.fold_mean:.4f} ± {m.fold_sd:.4f}, birleşik {m.pooled_macro_f1:.4f}, sürücü ortalaması {m.driver_mean:.4f}.",
             f"16 − 07 farkı fold ortalamasında {d.fold_mean:+.4f}, birleşik Makro F1'de {d.pooled_macro_f1:+.4f}, sürücü ortalamasında {d.driver_mean:+.4f}.",
             f"Eşleştirilmiş sürücü bootstrap %95 aralığı [{lo:+.4f}, {hi:+.4f}].",
             ("Aralık sıfırı içeriyor. Farkın yönü belirsiz." if lo<=0<=hi else
              "Aralık bu sürücü örnekleminde " + ("16" if lo>0 else "07") + " lehine."),
             "Aralık sabit OOF tahminlerine dayanır ve yeniden eğitim değişkenliğini kapsamaz.",
             f"Makro F1 {sum(diff>0)} sürücüde arttı, {sum(diff<0)} sürücüde düştü, {sum(diff==0)} sürücüde aynı kaldı.",
             f"Kaçırılan uykulu klip sayısındaki değişim {d.FN:+.0f}, yanlış alarm değişimi {d.FP:+.0f}.",
             counts.to_string(), "", "S06 ve S10",focus.round(4).to_string(index=False)]
    text = "\n".join(lines)
    tmp = ctx.out/"rapor.partial"
    tmp.write_text(text,encoding="utf8")
    tmp.replace(ctx.out/"sonuc_raporu.txt")
    print(text,"\n",ctx.out)

