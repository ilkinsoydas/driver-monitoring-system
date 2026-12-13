"""Yalnızca doğrulama kliplerini okuyan deney ve özellik denetimi."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
import efficientnet_mediapipe as engine
import mediapipe_only as only
import mediapipe_durations as dur
import mediapipe_blink as blink
from baseline_reports import scores
from baseline_data import digest
from mediapipe_hybrid import FeatureCache, file_sha, AlignedClips

MODELS = ("07","08","09","10")
VERSION = "23bb065ee59edd7cd30312bb9c78a2085910d9d9c86383f72275907e5ed6f1a4"
HAND = "mediapipe_hand_mouth_stacked_lstm_h64_allfolds_v1"
read = only.read_json


def roots(project):
    base = project/"outputs/cnn_lstm"
    return dict(zip(MODELS, (
        base/"mediapipe_only_stacked_lstm"/only.RUN_ID,
        base/"mediapipe_durations_stacked_lstm"/dur.RUN_ID,
        base/"mediapipe_blink_stacked_lstm"/blink.RUN_ID,
        base/"hand_gestures/mouth_candidate"/HAND)))


def csv(path, table, index=False):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(".csv.partial")
    table.to_csv(tmp,index=index,encoding="utf-8-sig")
    tmp.replace(path)


def require(ok,detail):
    if not ok:
        raise ValueError(str(detail))


@dataclass(frozen=True,kw_only=True)
class Mouth(engine.LandmarkConfig):
    input_size: int = 4
    expected_width = 4
    channel: str
    rules: dict


def signals(video, cache, meta, hand):
    path = cache.path(video)
    with np.load(path,allow_pickle=False) as z:
        t = z["time_s"]
        dt = dur.check_timing(video,meta,t,z["frame"],z["source_sha"].item(),cache.spec["recipe"]["fps"])
    x,valid,_ = cache.read(video,meta["source_sha"])
    with np.load(hand/path.name,allow_pickle=False) as z:
        h = z["mouth_candidate"]
        require(z["video_id"].item()==video and np.array_equal(z["time_s"],t)
                and h.shape==(100,) and np.isin(h,[-1,0,1]).all(),video)
        identity = z["identity"].item()
    return x,valid,t,h.astype(np.float32),file_sha(path),identity,dt


def load_signals(project,audit,configs,out,version=VERSION,timing=dur.TIMING):
    records = read(timing)
    ids = sorted(audit.eligible)
    require(set(records)==set(ids),"Zaman kaydı farklı: "+str(set(records)^set(ids)))
    cache = FeatureCache.open(project/"outputs/cnn_lstm/mediapipe_vanilla_lstm/feature_cache",version)
    root = project/"outputs/hand_gesture_pilot/mouth_channels"
    targets = {configs["10",f]["data"] for f in range(4)}
    require(len(targets)==1,"10 veri sürümleri farklı")
    key = digest([audit.signature,version,records,sorted(targets),file_sha(__file__)])
    local = out/"cache"/key
    local.mkdir(exist_ok=True,parents=True)
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    require(folders,f"El-ağız cache’i eksik: {root}")
    failures = []
    for folder in folders:
        store = local/folder.name
        store.mkdir(exist_ok=True)
        data, hashes, hands, errors = {},[],[],[]
        for v in tqdm(ids,desc="EAR/MAR ve el-ağız hizası"):
            try:
                path = store/cache.path(v).name
                if not path.exists():
                    x,ok,t,h,sha,identity,dt = signals(v,cache,records[v],folder)
                    with path.with_suffix(".partial").open("wb") as stream:
                        np.savez_compressed(stream,v=v,x=x,ok=ok,t=t,h=h,sha=sha,identity=identity,dt=dt,
                            check=hashlib.sha256(x.tobytes()+ok.tobytes()+t.tobytes()+h.tobytes()).hexdigest())
                    path.with_suffix(".partial").replace(path)
                with np.load(path,allow_pickle=False) as z:
                    x,ok,t,h = (z[k] for k in ("x","ok","t","h"))
                    require(z["v"].item()==v and z["check"].item()==hashlib.sha256(
                        x.tobytes()+ok.tobytes()+t.tobytes()+h.tobytes()).hexdigest(),path)
                    data[v] = (x,ok,t,h,float(z["dt"].item()))
                    hashes.append((v,z["sha"].item()))
                    hands.append((v,z["identity"].item(),h.tolist()))
            except Exception as exc:
                errors.append(dict(video_id=v,folder=folder.name,error=str(exc)))
        if errors:
            failures.extend(errors)
            continue
        sig = digest([audit.signature,version,only.REFERENCE_ID,hashes])
        if digest([sig,hands]) not in targets:
            failures.append(dict(folder=folder.name,error="10 kanal özeti farklı"))
            continue
        expected = {"07":sig,"08":digest([sig,records,only.RUN_ID]),
                    "09":digest([sig,records,only.RUN_ID,blink.RUN_ID]),"10":digest([sig,hands])}
        for (m,f),c in configs.items():
            require(c["data"]==expected[m],f"{m} fold {f} cache özeti farklı")
        if failures:
            print("Eşleşmeyen alternatif cache kayıtları",len(failures))
            csv(out/"alternatif_cache.csv",pd.DataFrame(failures))
        return data
    csv(out/"cache_hatalari.csv",pd.DataFrame(failures))
    raise ValueError(f"07/10 cache kayıtları eşleşmedi: {out/'cache_hatalari.csv'}")


def channels(data, c8, c9):
    x,ok,t,h,dt = data
    a = c8["duration_thresholds"]
    cfg = blink.BlinkConfig(**c9["protocol"]["config"])
    require(dt==a["seconds_per_frame"]==cfg.interval_seconds,"Kare aralığı farklı")
    d = dur.durations(x,ok,a["ear_below"],a["mar_above"],dt)
    counts,events = cfg.detect(x[:,0],ok)
    return {"08":d,"09":counts[:,None],"10":h[:,None]},events


def describe(data,extra,events):
    x,ok,t,h,dt = data
    y = x[ok]
    d = extra["08"][ok]
    result = {"landmark_valid":ok.mean(),"hand_valid":(h>=0).mean(),
              "hand_seconds":float((h==1).sum()*dt) if (h>=0).any() else np.nan,
              "hand_present":float((h==1).any()) if (h>=0).any() else np.nan,
              "blink_count":int(events.sum()) if ok.any() else np.nan}
    for j,name in enumerate(("EAR","MAR")):
        values = y[:,j]
        for label,func in (("mean",np.mean),("std",np.std),("min",np.min),("max",np.max)):
            result[name+"_"+label] = func(values) if len(y) else np.nan
        for q in (5,10,25,50,75,90,95):
            result[name+("_median" if q==50 else f"_p{q}")] = np.percentile(values,q) if len(y) else np.nan
        tag = ("eye_closed","mouth_open")[j]
        result[tag+"_longest_s"] = d[:,j].max() if len(y) else np.nan
        result[tag+"_ratio"] = (d[:,j]>0).mean() if len(y) else np.nan
    return result


@torch.inference_mode()
def infer(folder,cfg,identity,rows,data,extra,model_id,epoch,device):
    state = torch.load(folder/"best_model.pt",map_location="cpu",weights_only=True)
    require(state["identity"]==identity and state["epoch"]==epoch,folder/"best_model.pt")
    require(not cfg.amp or device.type=="cuda","AMP için CUDA gerekli")
    model = engine.TemporalHead(cfg)
    model.load_state_dict(state["model"],strict=True)
    model.to(device).eval()
    seq = AlignedClips(rows,rows,{r["video_id"]:data[r["video_id"]][:2] for r in rows},
                       identity["feature_scaler"]).landmarks
    result = []
    for i in range(0,len(rows),cfg.batch_size):
        part = rows[i:i+cfg.batch_size]
        batch = []
        for r in part:
            v = r["video_id"]
            tensor = seq[v]
            if model_id!="07":
                tensor = torch.cat((tensor,torch.from_numpy(extra[v][model_id])),dim=1)
            batch.append(tensor)
        with torch.autocast(device_type=device.type,enabled=cfg.amp):
            logits = model(torch.stack(batch).to(device))
        for row,p in zip(part,logits.float().sigmoid().tolist(),strict=True):
            result.append(row | dict(drowsiness_probability=p,predicted_label=int(p>=cfg.threshold)))
    return pd.DataFrame(result)


def predictions(folder,c,m,rows,data,extra,out,device):
    cfg = {"07":engine.LandmarkConfig,"08":dur.DurationConfig,"09":blink.BlinkConfig,
           "10":Mouth}[m](**c["protocol"]["config"])
    if m=="10":
        require(cfg.channel=="mouth_candidate",folder)
    metrics = read(folder/"validation_metrics.json")
    epoch = metrics["best_epoch"]
    history = pd.read_csv(folder/"training_history.csv",float_precision="round_trip")
    best = history.loc[history.val_macro_f1.idxmax()]
    require(len(history)==read(folder/"complete.json")["epochs"] and best.epoch==epoch and
            np.isclose(best.val_macro_f1,metrics["macro_f1"]),f"En iyi epoch farklı: {folder}")
    path = folder/"validation_predictions.csv"
    source = "kayıtlı"
    if not path.is_file():
        source = "çıkarım"
        key = digest([c,epoch,file_sha(folder/"best_model.pt"),file_sha(__file__)])
        path = out/"inference"/(key+".csv")
    if path.is_file():
        frame = pd.read_csv(path,float_precision="round_trip")
    else:
        frame = infer(folder,cfg,c,rows,data,extra,m,epoch,device)
    expected = pd.DataFrame(rows).set_index("video_id").sort_index()
    require(frame.video_id.is_unique,f"Çift tahmin: {folder}")
    frame = frame.set_index("video_id").sort_index()
    require(expected.index.equals(frame.index) and (frame.driver_id==expected.driver_id).all()
            and (frame.true_label==expected.true_label).all(),f"Doğrulama kimliği farklı: {folder}")
    p = frame.drowsiness_probability
    require(p.between(0,1).all() and (frame.predicted_label==(p>=cfg.threshold).astype(int)).all(),folder)
    measured = scores(frame)
    for k,value in measured.items():
        if source=="çıkarım" and k in ("roc_auc","average_precision"):
            # Farklı donanımlarda yakın olasılıkların sıralaması değişebilir.
            if value is not None and not np.isclose(value,metrics[k],atol=1e-6):
                print(folder,k,"sıralama farkı",value,metrics[k])
            continue
        if value is not None:
            require(np.allclose(value,metrics[k],atol=1e-6),f"{folder}: {k} raporla uyuşmuyor")
    if not path.exists():
        csv(path,frame.reset_index())
    return frame,source,epoch


def assemble(project,metadata,out,device,expected=1639,version=VERSION,timing=dur.TIMING):
    audit = engine.SplitAudit(metadata)
    plans = audit.plans
    ids = [r["video_id"] for f in range(4) for r in plans[f][1]]
    require(len(ids)==len(set(ids))==expected and set(ids)==audit.eligible
            and all(audit.rows[v]["split"]=="train_val" for v in ids),"Geliştirme kapsamı farklı")
    runs = roots(project)
    configs,reports = {},{}
    for m,root in runs.items():
        summary = root/"fold_results.csv"
        if summary.is_file():
            reports[m] = pd.read_csv(summary).set_index("fold")
            require(reports[m].index.is_unique and set(reports[m].index)==set(range(4)),summary)
        else:
            print(m,"fold_results.csv yok, fold raporları doğrulanacak.")
        for f in range(4):
            folder = root/f"fold_{f}"
            c = read(folder/"config.json")
            require(c["run_id"]==root.name and c["fold"]==f and c["split"]==digest(plans[f]),folder)
            configs[m,f] = c
    data = load_signals(project,audit,configs,out,version,timing)
    clips,stats,checks = [],{},[]
    for f in range(4):
        train,rows = plans[f]
        training = np.concatenate([data[r["video_id"]][0][data[r["video_id"]][1]] for r in train])
        std = training.std(0)
        a = configs["08",f]["duration_thresholds"]
        params = configs["08",f]["protocol"]["config"]
        for j,(name,k,q) in enumerate([("ear_below","ear_threshold",.2),("mar_above","mar_threshold",.8)]):
            threshold = params[k] if params[k] is not None else np.quantile(training[:,j],q)
            require(np.isclose(a[name],threshold),f"08 fold {f} eşik farklı: {k}")
        frame = pd.DataFrame(rows).set_index("video_id")
        frame["fold"] = f
        extra = {}
        for v in frame.index:
            extra[v],events = channels(data[v],configs["08",f],configs["09",f])
            stats[v] = describe(data[v],extra[v],events)
        for m,root in runs.items():
            c = configs[m,f]
            sc = c["feature_scaler"]
            require(len(training)==sc["training_valid_frames"] and np.allclose(sc["mean"],training.mean(0))
                    and np.allclose(sc["std"],np.where(std>0,std,1)),f"Scaler farklı: {m}/{f}")
            result,source,epoch = predictions(root/f"fold_{f}",c,m,rows,data,extra,out,device)
            frame["prediction_"+m] = result.predicted_label
            frame["probability_"+m] = result.drowsiness_probability
            s = scores(result)
            if m in reports:
                values = dict(best_epoch=epoch,macro_f1=s["macro_f1"],drowsiness_recall=s["recall"],
                              false_negative_count=s["false_negative_count"],false_positive_count=s["confusion_matrix"][0][1])
                for k,val in values.items():
                    if k in reports[m]:
                        require(np.isclose(reports[m].loc[f,k],val),f"Özet farklı: {m}/{f}/{k}")
            checks.append(dict(model=m,fold=f,best_epoch=epoch,source=source,clips=len(rows),
                               threshold=c["protocol"]["config"]["threshold"],macro_f1=s["macro_f1"]))
        clips.append(frame)
    table = pd.concat(clips,verify_integrity=True)
    table["error_count"] = table.filter(regex="^prediction_").ne(table.true_label,axis=0).sum(axis=1)
    table["mean_drowsiness_probability"] = table.filter(regex="^probability_").mean(axis=1)
    features = pd.DataFrame.from_dict(stats,orient="index").reindex(table.index)
    table = table.join(features).reset_index()
    csv(out/"oof.csv",table)
    csv(out/"kontrol.csv",pd.DataFrame(checks))
    print("Doğrulama raporları eşleşti.",len(table),"klip")
    return table,data,list(features.columns)

