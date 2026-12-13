"""19 • Süre ve hareket öncelikli zamansal dikkat."""
import io, hashlib
from scipy.signal import find_peaks
from scipy.ndimage import median_filter, maximum_filter1d
from relative_mar import Features, dur, CHANNELS
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from types import SimpleNamespace
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from tqdm import tqdm
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from baseline_data import LABELS, CLASS
import relative_mar as ref
from relative_mar import (engine, eye, check, read, digest, write_json, write_csv,
                          file_sha, FOLD_IDS, show_table, figure, KEY)

RUN_ID = "mediapipe_duration_attention_19_v1"
NAMES = ["19A","19B","19C","19D","19E"]
EXPECTED = dict(input_size=4,hidden_size=64,num_layers=2,dropout=.3,batch_size=32,
                epochs=50,patience=25,learning_rate=.001,weight_decay=.0001,
                grad_clip=1.,seed=42,threshold=.5,amp=False)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hardware(device):
    cores = os.cpu_count() or 1
    if hasattr(os,"sched_getaffinity"):
        cores = min(cores,len(os.sched_getaffinity(0)))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        cap,period = quota.read_text().split()
        if cap!="max":
            cores = min(cores,max(1,int(cap)//int(period)))
    torch.set_num_threads(min(cores,4))
    gpu = device.type=="cuda"
    info = dict(device=str(device),cuda=torch.cuda.is_available(),torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(device) if gpu else None,
                free_gpu_GiB=round(torch.cuda.mem_get_info(device)[0]/2**30,2) if gpu else None,
                cores=cores,threads=torch.get_num_threads(),workers=0,
                available_RAM_GiB=round(psutil.virtual_memory().available/2**30,2))
    print("Cihaz ve kullanılabilir kaynaklar",info)
    return info


def setup(project,metadata,settings,device,info):
    check(LABELS=={"not drowsiness":0,"drowsiness":1},"Sınıf eşlemesi farklı")
    print("0 = Uyanık • 1 = Uykulu")
    ctx = ref.setup(project,metadata)
    ctx.device,ctx.info,ctx.settings = device,info,settings
    ctx.out = ctx.base/RUN_ID
    ctx.out.mkdir(exist_ok=True,parents=True)
    saved = read(ctx.roots["16"]/"config.json")
    check(saved["run_id"]==ref.RUN_ID and saved["channels"]==ref.CHANNELS
          and saved["source_07"]==ctx.saved[0]["data"] and saved["optimizer"]=="AdamW"
          and saved["loss"]=="BCEWithLogitsLoss","16 kaynak ayarları farklı")
    params = saved["config"]
    ctx.cfg07 = ctx.cfg
    ctx.cfg = ref.Config(**params)
    ctx.sig16 = saved["data"]
    for f in FOLD_IDS:
        c = read(ctx.roots["16"]/f"fold_{f}/config.json")
        check(c["protocol"]["config"]==params and c["data"]==saved["data"]
              and c["split"]==digest(ctx.plans[f]) and c["fold"]==f
              and c["run_id"]==ref.RUN_ID and c["protocol"]["optimizer"]=="AdamW"
              and c["protocol"]["loss"]=="BCEWithLogitsLoss",f"16 fold {f} uyumsuz")
        for part in ctx.plans[f]:
            check(all(r["true_label"]==LABELS[ctx.audit.rows[r["video_id"]][CLASS]] for r in part),f)
    print("16 kayıtlı ayarları",params)
    print("Farklar (beklenen, kayıtlı)",{k:[v,params[k]] for k,v in EXPECTED.items() if params[k]!=v} or "yok")
    local = SimpleNamespace(**vars(ctx))
    local.out = ctx.out/"preparation"
    load_source(local)
    ctx.features,ctx.signature = local.features,local.signature
    ctx.times = local.times
    ctx.settings["seed"] = ctx.cfg.seed
    return ctx


def load_source(ctx):
    ctx.times = {}
    cache = eye.FeatureCache.open(ctx.base/"mediapipe_vanilla_lstm/feature_cache",eye.VERSION)
    timing = read(dur.TIMING)
    check(set(timing)==ctx.audit.eligible,"Zaman kayıtları farklı")
    features = Features()
    for v in tqdm(sorted(ctx.audit.eligible),desc="07 → RAM"):
        buf = cache.path(v).read_bytes()
        with np.load(io.BytesIO(buf),allow_pickle=False) as z:
            ctx.times[v] = z["time_s"]
            dur.check_timing(v,timing[v],ctx.times[v],z["frame"],z["source_sha"].item(),
                             cache.spec["recipe"]["fps"])
            check(z["version"].item()==eye.VERSION and np.array_equal(z["video_id"],np.repeat(v,100)),v)
            features.add(v,np.column_stack((z["ear_mean"],z["mar"])),z["landmark_ok"],
                         hashlib.sha256(buf).hexdigest(),float(z["extraction_seconds"].item()))
    sig = digest([ctx.audit.signature,eye.VERSION,ref.ref.REFERENCE_ID,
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
    ctx.signature = digest([sig,CHANNELS,file_sha(ref.__file__),file_sha(eye.__file__)])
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


def groups(rows):
    return sorted({r["driver_id"] for r in rows})


def distribution(f,i,name,rows):
    n = sum(r["true_label"] for r in rows)
    check(0<n<len(rows),f"Tek sınıf {f}/{i}/{name}")
    return dict(outer=f,inner=i,part=name,drivers=" ".join(groups(rows)),awake=len(rows)-n,drowsy=n)


def nested(ctx):
    # Aynı sıralama ve tohumla 17 iç ayrım protokolü.
    ctx.inner = {}
    stats = []
    ids = lambda p:{r["video_id"] for r in p}
    seen = []
    for f in FOLD_IDS:
        tr,va = ctx.plans[f]
        seen.extend(r["video_id"] for r in va)
        assert not set(groups(tr)) & set(groups(va))
        check(not ids(tr)&ids(va) and ids(tr)|ids(va)==set(ctx.features),"Dış kapsam")
        stats.extend([distribution(f,"–","eğitim",tr),distribution(f,"–","doğrulama",va)])
        split = StratifiedGroupKFold(n_splits=ctx.settings["inner"],shuffle=True,
                                     random_state=ctx.settings["seed"])
        ctx.inner[f] = []
        for i,(a,b) in enumerate(split.split(tr,[r["true_label"] for r in tr],[r["driver_id"] for r in tr])):
            x,y = [tr[j] for j in a],[tr[j] for j in b]
            assert not set(groups(x)) & set(groups(y))
            assert not set(groups(x+y)) & set(groups(va))
            check(ids(x)|ids(y)==ids(tr) and not ids(x)&ids(y),"İç ayrım")
            ctx.inner[f].append((x,y))
            stats.extend([distribution(f,i,"eğitim",x),distribution(f,i,"doğrulama",y)])
        check(sorted(r["video_id"] for _,b in ctx.inner[f] for r in b)==sorted(ids(tr)),"İç kapsam")
    check(sorted(seen)==sorted(ctx.features),"OOF kapsamı")
    plan = dict(run_id=RUN_ID,data=ctx.signature,config=asdict(ctx.cfg),settings=ctx.settings,
                splits=digest([ctx.plans,ctx.inner]),motion=ctx.motion_key,
                code={p.name:file_sha(p) for p in Path(__file__).parent.glob("*.py")})
    path = ctx.out/"config.json"
    if path.exists():
        check(read(path)==plan,"Ayar, veri veya yöntem değişti. Kayıtlar korunuyor.")
    else:
        write_json(path,plan)
    ctx.key = digest(plan)
    write_csv(ctx.out/"splits.csv",stats)
    show_table(pd.DataFrame(stats))
    path = ctx.out/"hardware.json"
    logs = read(path) if path.exists() else []
    if logs and logs[-1]["device"]!=ctx.info["device"]:
        print("Cihaz değişti. Sayısal farklar olabilir.")
    write_json(path,logs+[ctx.info | dict(time=now())])


def prepare(ctx,parts):
    bundles = [(SimpleNamespace(dataset=p),p) for p in parts]
    datasets,scaler,_,_ = engine.prepare_features(ctx.features,bundles)
    tr,va = [engine.LandmarkSequences(d) for d in datasets]
    extra = ctx.cfg.extend_sequences(tr,va,ctx.features)
    device = ctx.device
    if device.type=="cuda" and torch.cuda.mem_get_info(device)[0]<256*2**20:
        device = torch.device("cpu")
    def pack(ds):
        x = torch.stack([ds.landmarks[r["video_id"]] for r in ds.ordered])
        y = torch.tensor([r["true_label"] for r in ds.ordered],dtype=torch.float32)
        scores = np.stack([ctx.prior[r["video_id"]] for r in ds.ordered])
        return x.to(device),y.to(device),torch.from_numpy(scores).to(device)
    return pack(tr),pack(va),dict(ear_mar=scaler,**extra)


def counts(tp,tn,fp,fn):
    def ratio(a,b):
        return a/b if b else 0.
    r,p,s = ratio(tp,tp+fn),ratio(tp,tp+fp),ratio(tn,tn+fp)
    f1 = ratio(2*tp,2*tp+fp+fn)
    return dict(macro_f1=(f1+ratio(2*tn,2*tn+fp+fn))/2,accuracy=(tp+tn)/(tp+tn+fp+fn),
                recall=r,precision=p,specificity=s,F1=f1,F2=ratio(5*tp,5*tp+4*fn+fp),
                balanced_accuracy=(r+s)/2,TP=tp,TN=tn,FP=fp,FN=fn)


def score(y,h):
    y,h = np.asarray(y,bool),np.asarray(h,bool)
    return counts(*[int(mask.sum()) for mask in (y&h,~y&~h,~y&h,y&~h)])


def ranking(y,p):
    precision,recall,_ = precision_recall_curve(y,p)
    return dict(roc_auc=float(roc_auc_score(y,p)),pr_auc=float(auc(recall,precision)))


def recover(folder,key):
    candidates = []
    for path in folder.glob("resume_*.pt"):
        try:
            with ZipFile(path) as z:
                check(z.testzip() is None,path)
            item = torch.load(path,map_location="cpu",weights_only=False)
            check(all(k in item for k in ("rng","model","optimizer","progress","seq","amp","key")),path)
        except Exception as exc:
            print("Bozuk yedek",path,exc)
            continue
        check(item["key"]==key,"Checkpoint kimliği farklı")
        candidates.append(item)
    if candidates:
        return max(candidates,key=lambda x:x["seq"])
    check(not list(folder.glob("resume_*.pt")) and not (folder/"complete.json").exists(),
          f"Geçerli devam kaydı yok {folder}")


def duration(t):
    t = int(t)
    return f"{t//3600:02}:{t//60%60:02}:{t%60:02}"


def status(ctx):
    eta = np.mean(ctx.durations)*(ctx.total-ctx.count) if len(ctx.durations)>=2 else None
    return (f"{ctx.count}/{ctx.total} • geçen {duration(time.monotonic()-ctx.started)} "
            f"• kalan {duration(eta) if eta is not None else 'ölçülüyor'} • kayıt {now()}")



PRIOR = ["eye_duration_score","yawn_candidate_score","joint_score"]
ACTIVE = {"19A":(),"19B":(0,),"19C":(1,),"19D":(0,1),"19E":(0,1,2)}
ALPHA = ["alpha_eye","alpha_yawn","alpha_joint"]
CONTROL = "16-nested"


def spans(mask):
    edges = np.diff(np.r_[0,mask,0])
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))


def elapsed(mask,t,dt):
    out = np.zeros(len(t))
    for a,b in spans(mask):
        out[a:b] = t[a:b]-t[a]+dt
    return out


def eye_features(e,r,ok,t,dt,s):
    closed = np.zeros(len(e),bool)
    state = False
    for j in range(len(e)):
        if not ok[j] or e[j]>=.24 or (r[j]>=.85 and e[j]>.15):
            state = False
        elif e[j]<=.20 and (r[j]<=.72 or e[j]<=.15):
            state = True
        closed[j] = state
    d = elapsed(closed,t,dt)
    return dict(eye_closed=closed,eye_closed_duration=d,
                eye_duration_score=np.minimum(d/s["scale"],1.)**s["power"])


def mouth_features(m,ok,t,dt):
    keys = """mouth_open_duration mouth_peak_mar mouth_mean_mar mouth_amplitude
    relative_mouth_opening mouth_open_area mouth_opening_speed mouth_closing_speed
    mouth_rise_time mouth_fall_time mouth_time_to_peak mouth_plateau_duration
    mouth_peak_count mouth_local_peak_frequency mouth_oscillation mouth_direction_changes
    mouth_total_variation mouth_repeated_open_close_count continuous_open_duration
    dominant_peak_ratio plateau_ratio mouth_event_completeness amplitude_score duration_score
    plateau_score shape_score speech_likeness_score yawn_candidate_score mouth_open""".split()
    out = {k:np.zeros(len(t)) for k in keys}
    if not ok.any():
        return out
    smooth = np.zeros(len(t))
    for a,b in spans(ok):
        smooth[a:b] = median_filter(m[a:b],size=3,mode="nearest")
    q20,q90 = np.percentile(smooth[ok],[20,90])
    base = min(q20,.18)
    unit = max(.12,q90-base)
    z = np.where(ok,np.maximum(0,smooth-base),0.)
    out["relative_mouth_opening"] = z/unit
    for a,b in spans(ok):
        v = z[a:b]
        speed = np.r_[0,np.diff(v)/np.diff(t[a:b])]
        out["mouth_opening_speed"][a:b] = np.maximum(speed,0)
        out["mouth_closing_speed"][a:b] = np.maximum(-speed,0)
        opened = False
        for j in range(a,b):
            opened = z[j]>(.035 if opened else .065)
            out["mouth_open"][j] = opened
        ev = [(a+i,a+j) for i,j in spans(out["mouth_open"][a:b])]
        peaks = find_peaks(v,prominence=.045,distance=3)[0]+a
        # Komşu açılmalar ve belirgin tepeler yalnız aynı geçerli parçada sayılır.
        for i,j in ev:
            seg = z[i:j]
            amp = seg.max()
            n = len(seg)
            k = i+int(seg.argmax())
            dur_s = t[j-1]-t[i]+dt
            plateau = seg>=.8*amp
            flat = plateau.sum()*dt
            high = np.flatnonzero(plateau)+i
            rise,fall = t[high[0]]-t[i],t[j-1]-t[high[-1]]
            bounded = .5*int(i>a)+.5*int(j<b)
            l = max(a,int(np.searchsorted(t,t[i]-1.0)))
            h = min(b,int(np.searchsorted(t,t[j-1]+1.0,side="right")))
            near = z[l:h]
            num = int(((peaks>=l)&(peaks<h)).sum())
            repeated = max(0,sum(u<h and w>l for u,w in ev)-1)
            dv = np.diff(near)
            signs = np.sign(dv[abs(dv)>.012])
            changes = np.count_nonzero(np.diff(signs))
            tv = abs(dv).sum()
            freq = num/(t[h-1]-t[l]+dt)
            oscillation = max(0,tv-2*amp)/(tv+.05)
            dominance = amp/(amp+max(0,tv-2*amp)+1e-8)
            speech = 1-np.exp(-(.40*max(0,num-1)+.35*repeated+
                                .12*max(0,changes-1)+1.2*oscillation))
            strength = amp/(amp+.20)
            length = 1-np.exp(-(dur_s/1.15)**2)
            plateau_score = 1-np.exp(-flat/.65)
            shape = (.4+.35*dominance+.25*plateau_score)*(.8+.2*bounded)
            candidate = strength*length*shape*(1-.90*speech)
            values = dict(mouth_open_duration=dur_s,mouth_peak_mar=base+amp,
                mouth_mean_mar=smooth[i:j].mean(),mouth_amplitude=amp,mouth_open_area=seg.sum()*dt,
                mouth_rise_time=rise,mouth_fall_time=fall,mouth_time_to_peak=t[k]-t[i],
                mouth_plateau_duration=flat,mouth_peak_count=num,mouth_local_peak_frequency=freq,
                mouth_oscillation=oscillation,mouth_direction_changes=changes,mouth_total_variation=tv,
                mouth_repeated_open_close_count=repeated,dominant_peak_ratio=dominance,
                plateau_ratio=flat/dur_s,mouth_event_completeness=bounded,amplitude_score=strength,
                duration_score=length,plateau_score=plateau_score,shape_score=shape,
                speech_likeness_score=speech)
            for key,value in values.items():
                out[key][i:j] = value
            out["yawn_candidate_score"][i:j] = candidate*np.sqrt(seg/amp)
    out["continuous_open_duration"] = elapsed(out["mouth_open"],t,dt)
    return out


def motion(raw,r,ok,t,s):
    e,m = raw.T
    check(t.shape==(100,) and np.all(np.diff(t)>0),"Zaman ekseni")
    dt = float(np.median(np.diff(t)))
    valid = ok & np.isfinite(e) & np.isfinite(m) & np.isfinite(r)
    d = eye_features(e,r,valid,t,dt,s)
    d.update(mouth_features(m,valid,t,dt))
    narrow = np.where(valid,.5*np.clip((.32-e)/.17,0,1)+.5*np.clip((1-r)/.6,0,1),0)
    near = np.zeros(len(t))
    for a,b in spans(valid):
        near[a:b] = maximum_filter1d(narrow[a:b],size=2*round(.2/dt)+1)
    overlap = valid & (d["mouth_open"]>0) & (narrow>=.35)
    d.update(eye_mouth_overlap=overlap,eye_narrowing_score=narrow,
             eye_narrowing_during_mouth_open=narrow*d["mouth_open"],
             simultaneous_event_duration=elapsed(overlap,t,dt),
             joint_score=d["yawn_candidate_score"]*near)
    result = {k:np.asarray(x,np.float32) for k,x in d.items()}
    check(all(np.isfinite(x).all() and (x>=0).all() and not x[~valid].any()
              for x in result.values()),"Hareket sinyali")
    return result


def feature_cache(ctx):
    check(min(ctx.settings["scale"],ctx.settings["power"])>0,"Göz süresi parametreleri")
    ids = sorted(ctx.features)
    ctx.motion_key = digest([ctx.signature,ctx.settings["scale"],ctx.settings["power"],file_sha(__file__)])
    root = ctx.out/"feature_cache"/ctx.motion_key
    root.mkdir(parents=True,exist_ok=True)
    path,meta = root/"motion.npz",root/"manifest.json"
    if meta.is_file() and path.is_file() and read(meta)["sha"]==file_sha(path):
        with np.load(path,allow_pickle=False) as z:
            check(z["video_id"].tolist()==ids,"Önbellek sırası")
            data = {k:z[k] for k in z.files if k!="video_id"}
        print("Sürümlü hareket önbelleği yüklendi.")
    else:
        data = {}
        for j,v in enumerate(ids):
            raw,ok = ctx.features[v][0]
            row = motion(raw,ctx.features.relative[v],ok,ctx.times[v],ctx.settings)
            for k,x in row.items():
                if k not in data:
                    data[k] = np.empty((len(ids),100),np.float32)
                data[k][j] = x
        tmp = root/"motion.partial"
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,video_id=np.array(ids),**data)
        tmp.replace(path)
        write_json(meta,dict(sha=file_sha(path),key=ctx.motion_key,features=list(data)))
    ctx.ids,ctx.data = ids,data
    ctx.index = {v:j for j,v in enumerate(ids)}
    values = np.stack([data[k] for k in PRIOR],axis=-1)
    check(np.isfinite(values).all() and values.min()>=0 and values.max()<=1,"Öncelik aralığı")
    ctx.prior = dict(zip(ids,values))


def quality(ctx):
    labels = {r["video_id"]:r["true_label"] for f in FOLD_IDS for r in ctx.plans[f][1]}
    y = np.array([labels[v] for v in ctx.ids])
    valid = np.stack([ctx.features[v][0][1] for v in ctx.ids])
    rows = []
    for k,x in ctx.data.items():
        for name,mask in [("Tümü",np.ones(len(y),bool)),("Uyanık",y==0),("Uykulu",y==1)]:
            a = x[mask][valid[mask]]
            available = valid[mask].any(1)
            peak = x[mask].max(1)[available]
            if not len(a):
                raise ValueError("Geçerli ölçüm bulunamadı")
            p25,med,p75,p90,p95 = np.percentile(a,[25,50,75,90,95])
            rows.append(dict(feature=k,group=name,minimum=a.min(),maximum=a.max(),mean=a.mean(),
                median=med,std=a.std(),p25=p25,p75=p75,p90=p90,p95=p95,zero=(peak==0).sum(),
                active=(peak>0).sum(),invalid_frames=(~valid[mask]).sum(),missing_clips=(~available).sum(),
                near_zero=(peak<.01).mean(),saturated=(peak>=.99).mean() if k.endswith("_score") else np.nan))
            if name=="Tümü" and (a.std()<1e-5 or np.mean(abs(peak-np.median(peak))<1e-5)>.98):
                print("Uyarı • neredeyse sabit özellik veya klip maksimumu",k)
    table = pd.DataFrame(rows)
    write_csv(ctx.out/"feature_quality.csv",table)
    show_table(table[table.group=="Tümü"])
    fig,axes = plt.subplots(2,2,figsize=(11,6))
    ctx.activity = []
    for ax,k,cut in zip(axes.flat,["eye_closed_duration","yawn_candidate_score",
                                "speech_likeness_score","joint_score"],[1.,.2,.5,.1]):
        x = ctx.data[k].max(1)
        line = f"{k} ≥ {cut:g} • {sum(x>=cut)}/{len(x)} klip"
        ctx.activity.append(line)
        print(line)
        if (x<.01).mean()>.95 or (k.endswith("_score") and (x>=.99).mean()>.95):
            print("Uyarı • skor tabana veya tavana yığılmış",k)
        ax.hist([x[(y==j)&valid.any(1)] for j in (0,1)],bins=24,label=["Uyanık","Uykulu"])
        ax.set(title=line,xlabel="Klip maksimumu",ylabel="Klip")
        ax.legend()
    figure(fig,ctx.out/"quality.png")


class Attention(torch.nn.Module):
    def __init__(self,cfg,name,dim=64):
        super().__init__()
        base = engine.TemporalHead(cfg)
        self.lstm,self.dropout,self.classifier = base.lstm,base.dropout,base.classifier
        self.energy = torch.nn.Sequential(torch.nn.Linear(cfg.hidden_size,dim),torch.nn.Tanh(),
                                          torch.nn.Linear(dim,1,bias=False))
        self.active = ACTIVE[name]
        self.raw = torch.nn.ParameterDict({ALPHA[j]:torch.nn.Parameter(torch.tensor(-1.6094379))
                                           for j in self.active})

    def coefficients(self):
        return {k:float(3*v.detach().sigmoid()) for k,v in self.raw.items()}

    def forward(self,x,prior):
        h,_ = self.lstm(x)
        energy = self.energy(h).squeeze(-1).float()
        for j in self.active:
            energy = energy+3*self.raw[ALPHA[j]].sigmoid()*prior[:,:,j]
        valid = x[:,:,2].bool()
        safe = torch.where(valid.any(1,keepdim=True),energy,torch.zeros_like(energy))
        safe = safe.masked_fill(~valid & valid.any(1,keepdim=True),-torch.inf)
        weights = safe.softmax(dim=1)
        context = (weights[:,:,None]*h.float()).sum(1)
        return self.classifier(self.dropout(context)).squeeze(-1),weights


def forward(model,x,prior):
    return model(x,prior) if isinstance(model,Attention) else (model(x),None)


def finished(folder,key,attention):
    marker = folder/"complete.json"
    if not marker.exists():
        return False
    try:
        m = read(marker)
    except (ValueError,OSError):
        return False
    check(m.get("key")==key,f"Yanlış deney {folder}")
    names = {"best_model.pt","feature_scaler.json","history.csv","predictions.csv","result.json"}
    if attention:
        names.add("attention.npz")
    return set(m.get("files",{}))==names and all((folder/k).is_file() and file_sha(folder/k)==v
                                                for k,v in m["files"].items())


def fit(ctx,f,i,name,parts,prepared,epochs=None):
    final = i is None
    cfg,device = ctx.cfg,ctx.device
    limit = epochs if final else cfg.epochs
    folder = location(ctx,f,i,name)
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(run=ctx.key,outer=f,inner=i,model=name,limit=limit,split=digest(parts))
    key = digest(identity)
    label = f"{device} | Dış {f} İç {i if not final else 'nihai'} {name}"
    if finished(folder,key,name!=CONTROL):
        ctx.count += 1
        return read(folder/"result.json")
    saved = recover(folder,key)
    saved_is_new = saved is None
    if prepared[0] is None:
        prepared[0] = prepare(ctx,parts)
    (x,y,pri),(vx,vy,vpri),scale = prepared[0]
    engine.seed_everything(cfg.seed+f)
    model = (engine.TemporalHead(cfg) if name==CONTROL else Attention(cfg,name,ctx.settings["dim"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    amp_on = cfg.amp and device.type=="cuda"
    amp = torch.amp.GradScaler("cuda",enabled=amp_on)
    p = dict(history=[],counter=0,best=-1.,best_epoch=0,elapsed=0.)
    engine.new_epoch(p,1,len(x),cfg,f)
    seq = 0
    if saved:
        seq,p = saved["seq"],saved["progress"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if amp_on and saved["amp"]:
            amp.load_state_dict(saved["amp"])
        rng = saved["rng"]
        if device.type=="cpu":
            rng["cuda"] = []
        engine.restore_rng(rng)
        print(label,"devam",p["phase"],p["epoch"],p["train_count"],flush=True)
        del saved
    start = last = time.monotonic()
    def save():
        nonlocal seq,last
        engine.synchronized(device)
        seq += 1
        t = time.monotonic()
        p["elapsed"] += t-last
        last = t
        engine.atomic_checkpoint(folder/f"resume_{seq%2}.pt",
                dict(key=key,seq=seq,progress=p,model=model.state_dict(),optimizer=optimizer.state_dict(),
                     amp=amp.state_dict(),rng=engine.rng_state(),device=str(device)))
    def evaluate():
        model.eval()
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=amp_on):
            outputs = [forward(model,batch.to(device),aux.to(device)) for batch,aux in
                       zip(vx.split(cfg.batch_size),vpri.split(cfg.batch_size))]
            z = torch.cat([o[0] for o in outputs])
            weights = None if name==CONTROL else torch.cat([o[1] for o in outputs]).cpu().numpy()
            loss = loss_fn(z,vy.to(device)).item()
            prob = z.float().sigmoid().cpu().numpy().astype(float)
        check(np.isfinite(loss) and np.isfinite(prob).all(),label)
        return loss,prob,score(vy.cpu().numpy(),prob>=cfg.threshold),weights
    while p["phase"]=="train":
        epoch = p["epoch"]
        model.train()
        order = torch.tensor(p["order"][p["train_count"]:],dtype=torch.long,device=x.device)
        running = torch.zeros((),device=device,dtype=torch.float64)
        for ix in order.split(cfg.batch_size):
            if not len(ix):
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp_on):
                logits,_ = forward(model,x[ix].to(device),pri[ix].to(device))
                loss = loss_fn(logits,y[ix].to(device))
            amp.scale(loss).backward()
            amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=not amp_on)
            amp.step(optimizer)
            amp.update()
            p["train_count"] += len(ix)
            if final:
                p["train_loss"] += loss.item()*len(ix)
                save()
            else:
                running += loss.detach().double()*len(ix)
        check(p["train_count"]==len(x),"Batch kapsamı")
        tl = (p["train_loss"]+running.item())/len(x)
        check(np.isfinite(tl),label)
        alphas = {} if name==CONTROL else model.coefficients()
        row = dict(epoch=epoch,train_loss=tl,**alphas)
        if not final:
            vl,prob,m,att = evaluate()
            row.update(val_loss=vl,**m)
            if m["macro_f1"]>p["best"]:
                p.update(best=m["macro_f1"],best_epoch=epoch,counter=0,
                         attention=att,best_model=deepcopy(model.state_dict()),prob=prob)
            else:
                p["counter"] += 1
        p["history"].append(row)
        if epoch==limit or (not final and p["counter"]>=cfg.patience):
            p["phase"]="trained"
        else:
            engine.new_epoch(p,epoch+1,len(x),cfg,f)
        save()
        if epoch==1 or epoch%5==0 or p["phase"]=="trained":
            line = f"{label} | Epok {epoch} Eğitim {tl:.4f}"
            if not final:
                line += (f" Val {vl:.4f} F1 {m['macro_f1']:.4f} Recall {m['recall']:.4f} "
                         f"Özgüllük {m['specificity']:.4f} FN {m['FN']} FP {m['FP']} En iyi {p['best_epoch']}")
            print(line,{k:round(v,3) for k,v in alphas.items()},status(ctx),flush=True)
    if final and p["phase"]=="trained":
        vl,prob,m,att = evaluate()
        p["history"][-1].update(val_loss=vl,**m)
        p.update(prob=prob,attention=att,best_epoch=limit,phase="evaluated")
        save()
    prob = p["prob"]
    df = pd.DataFrame(parts[1]).assign(fold=f,probability=prob,prediction=(prob>=cfg.threshold).astype(int))
    result = dict(outer=f,inner=i,model=name,best_epoch=p["best_epoch"],epochs=len(p["history"]),
                  seconds=p["elapsed"],**score(df.true_label,df.prediction),**ranking(df.true_label,prob))
    result["parameters"] = sum(q.numel() for q in model.parameters())
    if name!=CONTROL:
        att = p["attention"]
        check(np.isfinite(att).all() and np.allclose(att.sum(1),1.,atol=1e-5),"Attention toplamı")
        result.update({k:p["history"][p["best_epoch"]-1][k] for k in model.raw})
        result["mean_max_attention"] = float(att.max(1).mean())
        result["mean_entropy"] = float(-(att*np.log(att.clip(1e-10))).sum(1).mean())
        tmp = folder/"attention.partial"
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,video_id=np.array(df.video_id.tolist()),weights=att)
        tmp.replace(folder/"attention.npz")
    engine.atomic_checkpoint(folder/"best_model.pt",dict(identity=identity,epoch=p["best_epoch"],
                             model=model.state_dict() if final else p["best_model"]))
    write_json(folder/"feature_scaler.json",scale)
    write_json(folder/"result.json",result)
    write_csv(folder/"history.csv",p["history"])
    write_csv(folder/"predictions.csv",df)
    files = {k:file_sha(folder/k) for k in ("best_model.pt","feature_scaler.json","history.csv",
                                           "predictions.csv","result.json")}
    if name!=CONTROL:
        files["attention.npz"] = file_sha(folder/"attention.npz")
    write_json(folder/"complete.json",dict(key=key,files=files,time=now()))
    ctx.count += 1
    if saved_is_new:
        ctx.durations.append(time.monotonic()-start)
    print(label,"tamamlandı",p["best_epoch"],{k:result[k] for k in ("macro_f1","recall","FN","FP")},status(ctx),flush=True)
    return result



def location(ctx,f,i,name):
    return ctx.out/name/f"fold_{f}"/("final" if i is None else f"inner_{i}")


def check_frame(ctx,f,df):
    expected = pd.DataFrame(ctx.plans[f][1]).assign(fold=f)
    check(df[KEY].to_dict("records")==expected[KEY].to_dict("records"),f"Dış doğrulama farklı {f}")
    p = df.drowsiness_probability
    check(p.between(0,1).all() and (df.predicted_label==(p>=ctx.cfg.threshold)).all(),"Tahmin hatası")


def reuse_control(ctx):
    # Kaynakta hiçbir dosya oluşturulmaz. Kararı ilk çalıştırmada sabitle.
    path = ctx.out/"control_source.json"
    if path.exists():
        record = read(path)
        check(record["key"]==ctx.key,path)
        if record["reuse"]:
            check(file_sha(ctx.out/"control.csv")==record["sha"],path)
        return record["reuse"]
    root = ctx.base/"mediapipe_relative_ear_mar_optuna_v1"
    try:
        plan = read(root/"config.json")
        check(plan["data"]==ctx.signature and plan["splits"]==digest([ctx.plans,ctx.inner]),"Veri veya ayrım")
        s = plan["settings"]
        cfg = asdict(ctx.cfg)
        for k,v in dict(epochs=ctx.cfg.epochs,patience=ctx.cfg.patience,threshold=ctx.cfg.threshold,
                        seed=ctx.cfg.seed,input_size=4,inner=ctx.settings["inner"],optimizer="AdamW",
                        loss="BCEWithLogitsLoss",pos_weight=1.).items():
            check(s[k]==v,f"{k} farklı")
        keys = ("hidden_size","num_layers","dropout","learning_rate","weight_decay","batch_size","grad_clip")
        check(not ctx.cfg.amp and {k:cfg[k] for k in keys}==plan["baseline"],"16 ayarları")
        frames,rows = [],[]
        for f in FOLD_IDS:
            parent = root/f"fold_{f}"
            d = parent/"nested_16"
            spec = read(parent/"control_params.json")
            c = read(d/"config.json")
            check(spec["trial"]==c["trial"]==0 and spec["params"]==plan["baseline"]
                  and c["data"]==digest(plan) and c["split"]==digest(ctx.plans[f])
                  and c["fold"]==f and c["kind"]=="control"
                  and c["protocol"]["config"]==(cfg | {"epochs":spec["epochs"]})
                  and read(d/"complete.json")["key"]==digest(c),d)
            hist = pd.read_csv(parent/"inner_fold_results.csv")
            trial = hist[hist.trial==0]
            check(sorted(trial.inner)==list(range(s["inner"])) and
                  int(trial.best_epoch.median())==spec["epochs"],parent)
            frame = pd.read_csv(d/"validation_predictions.csv",float_precision="round_trip")
            check_frame(ctx,f,frame)
            stats = read(d/"validation_metrics.json")
            check(np.isclose(ref.metric(frame)["macro_f1"],stats["macro_f1"]),d)
            frames.append(frame)
            rows.append(dict(outer=f,model=CONTROL,best_epoch=spec["epochs"],parameters=stats["parameters"],
                             seconds=stats["seconds"],inner_seconds=float(trial.seconds.sum())))
    except (ValueError,KeyError,OSError,TypeError,AttributeError) as exc:
        print("Bağımsız kontrol eğitilecek. 17 uyumsuz veya eksik",exc)
        write_json(path,dict(key=ctx.key,reuse=False))
        return False
    write_csv(ctx.out/"control.csv",pd.concat(frames,ignore_index=True))
    write_json(path,dict(key=ctx.key,reuse=True,sha=file_sha(ctx.out/"control.csv"),rows=rows))
    return True


def train(ctx,enabled):
    ctx.names = [n for n in NAMES if enabled[n]]
    check(ctx.names,"En az bir 19 modeli seçin")
    reuse = reuse_control(ctx)
    names = ([] if reuse else [CONTROL])+ctx.names
    ctx.started,ctx.count,ctx.durations = time.monotonic(),0,[]
    ctx.total = len(names)*len(FOLD_IDS)*(ctx.settings["inner"]+1)
    print("Toplam eğitim",ctx.total,"• kayıtlı kontrol kullanılıyor",reuse)
    ctx.frames,ctx.results,ctx.weights = {},[],{n:{} for n in ctx.names}
    if reuse:
        ctx.frames[CONTROL] = pd.read_csv(ctx.out/"control.csv",float_precision="round_trip")
        ctx.results.extend(read(ctx.out/"control_source.json")["rows"])
    history,inner,done = [],[],[]
    def mark(f,i,n):
        done.append([f,i,n])
        write_json(ctx.out/"progress.json",dict(key=ctx.key,updated=now(),completed=done,total=ctx.total))
        folder = location(ctx,f,i,n)
        history.append(pd.read_csv(folder/"history.csv").assign(model=n,outer=f,inner=i if i is not None else "final"))
    for f in FOLD_IDS:
        records = {n:[] for n in names}
        for i,parts in enumerate(ctx.inner[f]):
            shared = [None]
            for n in names:
                r = fit(ctx,f,i,n,parts,shared)
                records[n].append(r)
                inner.append(r)
                mark(f,i,n)
        shared = [None]
        for n in names:
            epochs = int(np.median([r["best_epoch"] for r in records[n]]))
            row = fit(ctx,f,None,n,ctx.plans[f],shared,epochs)
            row["inner_seconds"] = sum(r["seconds"] for r in records[n])
            mark(f,None,n)
            folder = location(ctx,f,None,n)
            df = pd.read_csv(folder/"predictions.csv",float_precision="round_trip").rename(
                columns={"probability":"drowsiness_probability","prediction":"predicted_label"})
            check_frame(ctx,f,df)
            ctx.frames.setdefault(n,[]).append(df)
            if n!=CONTROL:
                with np.load(folder/"attention.npz",allow_pickle=False) as z:
                    check(z["video_id"].tolist()==df.video_id.tolist(),folder)
                    ctx.weights[n].update(zip(z["video_id"].tolist(),z["weights"]))
            ctx.results.append(row)
            write_json(folder.parent/"complete.json",dict(key=ctx.key,epochs=epochs,model=n,fold=f))
        del shared
    for n in names:
        ctx.frames[n] = pd.concat(ctx.frames[n],ignore_index=True)
        write_json(ctx.out/n/"complete.json",dict(key=ctx.key,folds=list(FOLD_IDS)))
    write_csv(ctx.out/"inner_fold_results.csv",inner)
    write_csv(ctx.out/"training_history.csv",pd.concat(history,ignore_index=True))


def metrics(df):
    return score(df.true_label,df.predicted_label) | ranking(df.true_label,df.drowsiness_probability)


def compare(ctx):
    src = SimpleNamespace(**vars(ctx))
    src.signature = ctx.sig16
    old,t,_ = ref.collect(src,"16")
    ctx.frames = {"16":old,**ctx.frames}
    results = pd.DataFrame(ctx.results)
    alpha = results[results.model!=CONTROL].reindex(columns=["model","outer",*ALPHA,
                                  "mean_max_attention","mean_entropy"])
    write_csv(ctx.out/"alpha_by_fold.csv",alpha)
    show_table(alpha)
    if (alpha.mean_max_attention>.5).any():
        print("Uyarı • bazı fold’larda ortalama en yüksek dikkat ağırlığı 0,50 üzerinde.")
    rows,drivers,folds,wide = [],[],[],None
    fig,axes = plt.subplots(2,4,figsize=(15,7))
    for ax in axes.flat:
        ax.set_visible(False)
    for ax,(n,df) in zip(axes.flat,ctx.frames.items()):
        ax.set_visible(True)
        eye.confusion(ax,df,n)
        part = df[KEY].assign(**{"prediction_"+n:df.predicted_label,"probability_"+n:df.drowsiness_probability})
        wide = part if wide is None else wide.merge(part,on=KEY,validate="one_to_one")
        by = [dict(model=n,driver_id=k,clips=len(g),positive_rate=g.predicted_label.mean(),
                   **ref.metric(g)) for k,g in df.groupby("driver_id")]
        drivers.extend(by)
        per = []
        for f,g in df.groupby("fold"):
            if n=="16":
                rr = t[t.fold==f].iloc[0]
                sec,epoch,inner = rr.seconds,rr.best_epoch,0.
                size = sum(q.numel() for q in engine.TemporalHead(ctx.cfg).parameters())
            else:
                rr = results[(results.model==n)&(results.outer==f)].iloc[0]
                sec,epoch,inner,size = rr.seconds,rr.best_epoch,rr.inner_seconds,rr.parameters
            per.append(dict(model=n,fold=f,epochs=int(epoch),parameters=int(size),fit_seconds=sec,
                            inner_seconds=inner,**metrics(g)))
        folds.extend(per)
        a = pd.DataFrame(per)
        rows.append(dict(model=n,fold_mean=a.macro_f1.mean(),fold_sd=a.macro_f1.std(ddof=1),
                         driver_mean=np.mean([g["macro_f1"] for g in by]),**metrics(df),
                         parameters=int(a.parameters.iloc[0]),fit_seconds=a.fit_seconds.sum(),
                         inner_seconds=a.inner_seconds.sum(),total_seconds=a.fit_seconds.sum()+a.inner_seconds.sum()))
    figure(fig,ctx.out/"confusion_matrix.png")
    check(len(wide)==len(ctx.ids) and wide.video_id.is_unique,"OOF kapsamı")
    ctx.wide,ctx.drivers,ctx.table = wide,pd.DataFrame(drivers),pd.DataFrame(rows).set_index("model")
    write_csv(ctx.out/"oof_predictions.csv",wide)
    write_csv(ctx.out/"model_comparison.csv",rows)
    write_csv(ctx.out/"fold_results.csv",folds)
    show_table(ctx.table.reset_index())


def drivers(ctx):
    df = ctx.drivers
    write_csv(ctx.out/"driver_metrics.csv",df)
    ctx.focus = df[df.driver_id.isin(["S06","S10"])].sort_values(["driver_id","model"])
    show_table(ctx.focus)
    fig,axes = plt.subplots(2,2,figsize=(15,max(9,df.driver_id.nunique()*.8)))
    for ax,k,title in zip(axes.flat,["macro_f1","recall","specificity","accuracy"],
                           ["Makro F1","Duyarlılık","Özgüllük","Doğruluk"]):
        h = df.pivot(index="driver_id",columns="model",values=k).astype(float)
        ax.imshow(h,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(len(h.columns)),xticklabels=h.columns,yticks=range(len(h)),yticklabels=h.index,title=title)
        ax.tick_params(axis="x",rotation=25)
        for (i,j),v in np.ndenumerate(h.values):
            ax.text(j,i,f"{v:.3f}" if np.isfinite(v) else "—",ha="center",va="center",
                    color="white" if v>.55 else "black")
    figure(fig,ctx.out/"driver_heatmap.png")
    ctx.changes = []
    for a,b,title in [(CONTROL,"19A","Standart dikkat"),("19A","19B","Göz süresi"),
                     ("19A","19C","Esneme adayı"),("19B","19D","Göze ağız ekleme"),
                     ("19C","19D","Ağza göz ekleme"),("19D","19E","Eşzamanlılık")]:
        if a not in ctx.frames or b not in ctx.frames:
            continue
        part = df[df.model.isin([a,b])].copy()
        part["model"] = part.model.map({a:"07",b:"16"})
        lo,hi = ref.bootstrap(part)
        delta = ctx.table.loc[b]-ctx.table.loc[a]
        ctx.changes.append(dict(effect=title,pair=f"{a} → {b}",lo=lo,hi=hi,
                               **{k:delta[k] for k in ("macro_f1","recall","specificity","FN","FP")}))
    if ctx.changes:
        show_table(pd.DataFrame(ctx.changes))
        write_csv(ctx.out/"changes.csv",ctx.changes)


def examples(ctx):
    frame = ctx.wide.copy()
    for k in ("yawn_candidate_score","speech_likeness_score","eye_closed_duration","joint_score"):
        frame[k] = [ctx.data[k][ctx.index[v]].max() for v in frame.video_id]
    sets = {"Tüm klipler":frame}
    for title,k in [("En yüksek esneme adayı","yawn_candidate_score"),
                    ("En yüksek konuşma benzerliği","speech_likeness_score"),
                    ("En uzun kapanma","eye_closed_duration"),("En yüksek ortak skor","joint_score")]:
        sets[title] = frame.nlargest(25,k)
    sets["Yüksek aday • uyanık"] = frame[frame.true_label==0].nlargest(25,"yawn_candidate_score")
    sets["Düşük aday • uykulu"] = frame[frame.true_label==1].nsmallest(25,"yawn_candidate_score")
    if "19A" in ctx.names and "19E" in ctx.names:
        a,e = frame.prediction_19A==frame.true_label,frame.prediction_19E==frame.true_label
        sets["19A yanlış • 19E doğru"] = frame[~a&e]
        sets["19A doğru • 19E yanlış"] = frame[a&~e]
    write_csv(ctx.out/"examples.csv",pd.concat([g.assign(group=k) for k,g in sets.items()]))
    return {k:g.video_id.tolist() for k,g in sets.items()}


def chart(ctx,v,models,path=None):
    j,t = ctx.index[v],ctx.times[v]
    raw,ok = ctx.features[v][0]
    series = [("EAR",raw[:,0]),("Göreli EAR",ctx.features.relative[v]),("MAR",raw[:,1])]
    for label,k in [("Kapalı (sn)","eye_closed_duration"),("Göz skoru","eye_duration_score"),
                    ("Konuşma","speech_likeness_score"),("Esneme adayı","yawn_candidate_score"),
                    ("Ortak skor","joint_score")]:
        series.append((label,ctx.data[k][j]))
    fig,axes = plt.subplots(9,1,figsize=(13,13),sharex=True,gridspec_kw={"height_ratios":[1]*8+[2]})
    for ax,(label,x) in zip(axes,series):
        ax.plot(t,np.where(ok,x,np.nan),color="#176677")
        ax.set_ylabel(label,rotation=0,ha="right",va="center")
    for ax in axes[4:8]:
        ax.set_ylim(-.04,1.04)
    for n in models:
        ax = axes[-1]
        ax.plot(t,ctx.weights[n][v],label=n,linewidth=1.7)
    axes[-1].set(xlabel="Zaman (sn)",ylabel="Dikkat")
    if models:
        axes[-1].legend(ncol=len(models),loc="upper right")
    for ax in axes:
        ax.grid(alpha=.18)
        for a,b in spans(~ok):
            ax.axvspan(t[a]-.05,t[b-1]+.05,color="#999999",alpha=.22)
    fig.suptitle(v+" • gri alanlar geçersiz kareler")
    if path:
        figure(fig,path)
    else:
        fig.tight_layout()
        plt.show()
        plt.close(fig)


def explorer(ctx):
    import ipywidgets as w
    from IPython.display import display,clear_output
    sets = examples(ctx)
    group = w.Dropdown(options=list(sets),description="Grup",layout=w.Layout(width="420px"))
    clip = w.Dropdown(options=sets[group.value],description="Klip",layout=w.Layout(width="95%"))
    models = w.SelectMultiple(options=ctx.names,value=tuple(ctx.names),description="Modeller",rows=len(ctx.names))
    out = w.Output()
    def draw(*_):
        with out:
            clear_output(wait=True)
            if clip.value is None:
                print("Bu grupta klip bulunamadı.")
            else:
                chart(ctx,clip.value,models.value)
    def change(*_):
        clip.options = sets[group.value]
        draw()
    group.observe(change,names="value")
    clip.observe(draw,names="value")
    models.observe(draw,names="value")
    display(w.VBox([group,clip,models,out]))
    draw()
    return clip


REVIEW = ["Gerçek esneme","Konuşma","Gülme","Normal ağız hareketi","Belirsiz","Landmark hatası"]


def annotate(ctx,video,choice,note):
    check(video in ctx.index and choice in REVIEW,"Klip veya karar seçin")
    path = ctx.out/"manual_reviews.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    rows.append(dict(video_id=video,choice=choice,note=note,utc=now()))
    write_csv(path,rows)


def review(ctx,clip,archives,stage):
    import ipywidgets as w
    from IPython.display import display,Video
    from error_review import video_file
    player,msg = w.Output(),w.Output()
    open_button = w.Button(description="Seçili videoyu aç")
    choice = w.Dropdown(options=[("Karar seçin",None)]+[(k,k) for k in REVIEW])
    note = w.Text(placeholder="İsteğe bağlı not")
    save = w.Button(description="Kaydet",disabled=True)
    current = {}
    def reset(*_):
        current.clear()
        player.clear_output()
        msg.clear_output()
        choice.value,note.value,save.disabled = None,"",True
    def play(*_):
        reset()
        v = clip.value
        if not v:
            return
        with player:
            try:
                path = video_file(archives,v,stage)
                print(v)
                display(Video(filename=str(path),embed=True,html_attributes='controls style="width:85%"'))
                current["video"] = v
                save.disabled = False
            except Exception as exc:
                print("Video açılamadı",exc)
    def record(*_):
        msg.clear_output()
        with msg:
            if current.get("video")!=clip.value or not choice.value:
                print("Açılan klip için karar seçin.")
                return
            annotate(ctx,clip.value,choice.value,note.value)
            print("Kaydedildi",clip.value,choice.value)
            save.disabled = True
    clip.observe(reset,names="value")
    open_button.on_click(play)
    save.on_click(record)
    display(w.VBox([open_button,player,choice,note,save,msg]))


def report(ctx):
    lines = ["19 • Süre ve hareket öncelikli zamansal dikkat",
             "16 orijinal koşusunda epok dış doğrulama ile seçildi. Kontrollü karşılaştırma iç seçimli modeller arasındadır.",
             "Kontrol kaynağı "+("uyumlu 17 kaydı" if read(ctx.out/"control_source.json")["reuse"]
                              else "19 içinde bağımsız 16-nested eğitimi"),
             "Klip maksimumlarına dayalı betimsel sayımlar",*ctx.activity,
             "Konuşma ve esneme sinyalleri deneysel adaylardır. Doğrulanmış davranış etiketi yoktur.",
             "Dikkat dağılımı ve öğrenilen katsayılar nedensel açıklama değildir.",ctx.table.round(4).to_string()]
    for r in ctx.changes:
        lines.append(f"{r['pair']} • {r['effect']} • birleşik Makro F1 {r['macro_f1']:+.4f}, "
                     f"%95 aralık [{r['lo']:+.4f}, {r['hi']:+.4f}], duyarlılık {r['recall']:+.4f}, "
                     f"özgüllük {r['specificity']:+.4f}, FN {r['FN']:+.0f}, FP {r['FP']:+.0f}.")
    lines.extend(["Aralıklar sabit OOF tahminlerine dayanır. Yeniden eğitim değişkenliği dahil değildir.",
                  "S06 ve S10",ctx.focus.round(4).to_string(index=False)])
    for driver,g in ctx.focus.groupby("driver_id"):
        top = g[g.model!="16"].nlargest(1,"macro_f1").iloc[0]
        lines.append(f"{driver} • iç seçimli modellerde en yüksek Makro F1 {top.model} {top.macro_f1:.4f}, "
                     f"uykulu tahmin oranı {top.positive_rate:.3f}.")
    text = "\n".join(lines)
    tmp = ctx.out/"report.partial"
    tmp.write_text(text,encoding="utf8")
    tmp.replace(ctx.out/"sonuc_raporu.txt")
    print(text,"\n",ctx.out)

