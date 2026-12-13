"""Deney 18 • Sürücü bazlı ağırlık ve karar eşiği seçimi."""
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
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

from baseline_data import LABELS, CLASS
import relative_mar as ref
from relative_mar import (engine, eye, check, read, digest, write_json, write_csv,
                          file_sha, FOLD_IDS, show_table, figure, KEY)

RUN_ID = "mediapipe_relative_ear_mar_weighted_bce_v1"
NAMES = ["18A","18B","18C","18D"]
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
    ref.load(local)
    ctx.features,ctx.signature = local.features,local.signature
    return ctx


def groups(rows):
    return {r["driver_id"] for r in rows}


def nested(ctx):
    s = ctx.settings
    check(1. in s["weights"] and .5 in s["thresholds"] and min(s["weights"])>0
          and len(set(s["weights"]))==len(s["weights"]) and min(s["thresholds"])>0
          and max(s["thresholds"])<1 and min(s["max_f1_drop"],s["max_spec_drop"])>=0,"Seçim ayarları")
    ctx.inner = {}
    stats,seen = [],[]
    ids = lambda p:{r["video_id"] for r in p}
    def describe(f,i,parts):
        a,b = parts
        assert not groups(a)&groups(b)
        check(not groups(a)&groups(b) and not ids(a)&ids(b),"Sürücü veya klip kesişimi")
        for name,p in zip(("eğitim","doğrulama"),parts):
            n = sum(r["true_label"] for r in p)
            check(0<n<len(p),f"Tek sınıf {f}/{i}/{name}")
            stats.append(dict(outer=f,inner=i,part=name,drivers=" ".join(sorted(groups(p))),
                              awake=len(p)-n,drowsy=n))
    for f in FOLD_IDS:
        train,val = ctx.plans[f]
        describe(f,"–",(train,val))
        seen.extend(r["video_id"] for r in val)
        check(ids(train)|ids(val)==set(ctx.features),"Dış kapsam")
        splitter = StratifiedGroupKFold(n_splits=s["inner"],shuffle=True,random_state=ctx.cfg.seed)
        ctx.inner[f] = []
        for i,(a,b) in enumerate(splitter.split(train,[r["true_label"] for r in train],
                                               [r["driver_id"] for r in train])):
            x,y = [train[j] for j in a],[train[j] for j in b]
            assert not groups(x+y)&groups(val)
            check(ids(x+y)==ids(train),"İç kapsam")
            describe(f,i,(x,y))
            ctx.inner[f].append((x,y))
        check(sorted(r["video_id"] for _,y in ctx.inner[f] for r in y)==sorted(ids(train)),"İç OOF")
    check(sorted(seen)==sorted(ctx.features),"Dış OOF")
    plan = dict(run_id=RUN_ID,config=asdict(ctx.cfg),channels=ref.CHANNELS,settings=s,
                data=ctx.signature,splits=digest([ctx.plans,ctx.inner]),optimizer="AdamW",
                loss="BCEWithLogitsLoss",code={p.name:file_sha(p) for p in Path(__file__).parent.glob("*.py")})
    ctx.key = digest(plan)
    path = ctx.out/"config.json"
    if path.exists():
        check(read(path)==plan,"Ayar, veri, kod veya ayrım değişmiş. Mevcut çalışma korunuyor.")
    else:
        write_json(path,plan)
    write_csv(ctx.out/"splits.csv",stats)
    show_table(pd.DataFrame(stats))
    path = ctx.out/"hardware.json"
    logs = read(path) if path.exists() else []
    ctx.changed = any(any(h[k]!=ctx.info[k] for k in ("device","gpu","torch","threads")) for h in logs)
    if ctx.changed:
        print("Donanım veya çalışma ortamı değişti. Küçük sayısal farklar oluşabilir.")
    write_json(path,logs+[ctx.info | dict(time=now())])
    ctx.total = len(FOLD_IDS)*s["inner"]*len(s["weights"])
    ctx.started = time.monotonic()
    ctx.count = 0
    ctx.durations = []
    print("İç eğitim bütçesi",ctx.total)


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
        return x.to(device),y.to(device)
    return pack(tr),pack(va),dict(ear_mar=scaler,**extra)


def criterion(weight,device):
    return torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight],dtype=torch.float32,device=device))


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


def location(ctx,f,i,w):
    return ctx.out/f"fold_{f}"/("final" if i is None else f"inner_{i}")/f"weight_{w:.6g}"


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
            f"• iç kalan {duration(eta) if eta is not None else 'ölçülüyor'} • kayıt {now()}")


def finished(folder,key):
    marker = folder/"complete.json"
    if not marker.exists():
        return False
    try:
        m = read(marker)
    except (ValueError,OSError):
        return False
    check(m.get("key")==key,f"Yanlış deney {folder}")
    names = {"best_model.pt","feature_scaler.json","history.csv","predictions.csv","result.json"}
    return set(m.get("files",{}))==names and all((folder/k).is_file() and file_sha(folder/k)==v
                                                for k,v in m["files"].items())


def fit(ctx,f,i,w,parts,prepared,epochs=None):
    final = i is None
    cfg,device = ctx.cfg,ctx.device
    limit = epochs if final else cfg.epochs
    folder = location(ctx,f,i,w)
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(run=ctx.key,outer=f,inner=i,pos_weight=w,limit=limit,split=digest(parts))
    key = digest(identity)
    label = f"{device} | Dış {f} İç {i if not final else 'nihai'} w={w:g}"
    if finished(folder,key):
        if not final:
            ctx.count += 1
        return read(folder/"result.json")
    saved = recover(folder,key)
    if prepared[0] is None:
        prepared[0] = prepare(ctx,parts)
    (x,y),(vx,vy),scale = prepared[0]
    engine.seed_everything(cfg.seed+f)
    model = engine.TemporalHead(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    loss_fn = criterion(w,device)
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
            z = torch.cat([model(batch.to(device)) for batch in vx.split(cfg.batch_size)])
            loss = loss_fn(z,vy.to(device)).item()
            prob = z.float().sigmoid().cpu().numpy().astype(float)
        check(np.isfinite(loss) and np.isfinite(prob).all(),label)
        return loss,prob,score(vy.cpu().numpy(),prob>=.5)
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
                logits = model(x[ix].to(device))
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
        row = dict(epoch=epoch,train_loss=tl)
        if not final:
            vl,prob,m = evaluate()
            row.update(val_loss=vl,**m)
            if m["macro_f1"]>p["best"]:
                p.update(best=m["macro_f1"],best_epoch=epoch,counter=0,
                         best_model=deepcopy(model.state_dict()),prob=prob)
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
            print(line,status(ctx),flush=True)
    if final and p["phase"]=="trained":
        _,prob,_ = evaluate()
        p.update(prob=prob,best_epoch=limit,phase="evaluated")
        save()
    prob = p["prob"]
    df = pd.DataFrame(parts[1]).assign(fold=f,probability=prob,prediction=(prob>=.5).astype(int))
    result = dict(outer=f,inner=i,pos_weight=w,best_epoch=p["best_epoch"],epochs=len(p["history"]),
                  seconds=p["elapsed"],**score(df.true_label,df.prediction),**ranking(df.true_label,prob))
    engine.atomic_checkpoint(folder/"best_model.pt",dict(identity=identity,epoch=p["best_epoch"],
                             model=model.state_dict() if final else p["best_model"]))
    write_json(folder/"feature_scaler.json",scale)
    write_json(folder/"result.json",result)
    write_csv(folder/"history.csv",p["history"])
    write_csv(folder/"predictions.csv",df)
    files = {k:file_sha(folder/k) for k in ("best_model.pt","feature_scaler.json","history.csv",
                                           "predictions.csv","result.json")}
    write_json(folder/"complete.json",dict(key=key,files=files,time=now()))
    if not final:
        ctx.count += 1
        if p["epoch"]==len(p["history"]) and seq==len(p["history"]):
            ctx.durations.append(time.monotonic()-start)
    print(f"{label} tamamlandı • epok {p['best_epoch']} F1 {result['macro_f1']:.4f} "
          f"Recall {result['recall']:.4f}",status(ctx),flush=True)
    return result


def progress(ctx,phase,outer,**extra):
    write_json(ctx.out/"progress.json",dict(run=ctx.key,phase=phase,outer=outer,completed=ctx.count,
               total=ctx.total,time=now(),device=str(ctx.device),**extra))


def train_inner(ctx):
    ctx.count = 0
    rows = []
    ctx.pred,ctx.hist = {},[]
    for f in FOLD_IDS:
        for i,parts in enumerate(ctx.inner[f]):
            prepared = [None]
            for w in ctx.settings["weights"]:
                r = fit(ctx,f,i,w,parts,prepared)
                rows.append(r)
                folder = location(ctx,f,i,w)
                df = pd.read_csv(folder/"predictions.csv",float_precision="round_trip")
                check(df.video_id.tolist()==[a["video_id"] for a in parts[1]] and
                      df.probability.between(0,1).all(),"İç tahminler farklı")
                ctx.pred.setdefault((f,w),[]).append(df.assign(inner=i))
                ctx.hist.append(pd.read_csv(folder/"history.csv").assign(outer=f,inner=i,pos_weight=w))
                progress(ctx,"inner",f,inner=i,pos_weight=w)
            del prepared
        print("Dış",f,"iç eğitimler tamamlandı",status(ctx))
    ctx.pred = {k:pd.concat(v,ignore_index=True) for k,v in ctx.pred.items()}
    ctx.results = pd.DataFrame(rows)
    write_csv(ctx.out/"inner_fold_results.csv",rows)
    write_csv(ctx.out/"training_history.csv",pd.concat(ctx.hist,ignore_index=True))


def grid(ctx):
    rows = []
    for (f,w),df in ctx.pred.items():
        check(df.video_id.is_unique and set(df.video_id)=={r["video_id"] for r in ctx.plans[f][0]},
              "İç OOF eşleşmedi")
        y,p = df.true_label.to_numpy(),df.probability.to_numpy()
        areas = ranking(y,p)
        part = ctx.results.query("outer==@f and pos_weight==@w")
        epochs = int(part.best_epoch.median())
        for t in ctx.settings["thresholds"]:
            rows.append(dict(outer=f,pos_weight=w,threshold=t,epochs=epochs,
                        inner_seconds=float(part.seconds.sum()),**score(y,p>=t),**areas))
    ctx.grid = pd.DataFrame(rows)
    fixed = ctx.grid[ctx.grid.threshold==.5]
    write_csv(ctx.out/"pos_weight_results.csv",fixed)
    write_csv(ctx.out/"threshold_results.csv",ctx.grid)
    show_table(fixed[["outer","pos_weight","epochs","macro_f1","recall","specificity","precision","FN","FP"]])


def choose(table,s):
    refrow = table[(table.pos_weight==1)&(table.threshold==.5)].iloc[0]
    valid = table[(table.macro_f1>=refrow.macro_f1-s["max_f1_drop"]-1e-12)&
                  (table.specificity>=refrow.specificity-s["max_spec_drop"]-1e-12)]
    valid = valid.assign(distance=(valid.threshold-.5).abs().round(8))
    def best(df):
        if df.empty or df.recall.max()<=refrow.recall:
            return refrow
        return df.sort_values(["recall","macro_f1","F2","pos_weight","distance","threshold"],
                              ascending=[False,False,False,True,True,True]).iloc[0]
    selected = [refrow,best(valid[valid.threshold==.5]),best(valid[valid.pos_weight==1]),best(valid)]
    return {n:dict(pos_weight=float(r.pos_weight),threshold=float(r.threshold),epochs=int(r.epochs),
                   inner_recall=float(r.recall),inner_macro_f1=float(r.macro_f1),
                   inner_specificity=float(r.specificity),fallback=bool(n!="18A" and r.recall<=refrow.recall))
            for n,r in zip(NAMES,selected)}


def select(ctx):
    ctx.picks = {}
    for f in FOLD_IDS:
        ctx.picks[f] = choose(ctx.grid[ctx.grid.outer==f],ctx.settings)
        write_json(ctx.out/f"fold_{f}/best_parameters.json",ctx.picks[f])
    show_table(pd.DataFrame([dict(outer=f,model=n,**r) for f,p in ctx.picks.items() for n,r in p.items()]))
    write_json(ctx.out/"best_parameters.json",dict(source=RUN_ID,channels=ref.CHANNELS,
               model=asdict(ctx.cfg),settings=ctx.settings,folds=[
               dict(fold=f,split=digest(ctx.plans[f]),scenarios=ctx.picks[f]) for f in FOLD_IDS]))


def plots(ctx):
    fields = ["recall","macro_f1","specificity","precision","FN","FP","F2"]
    colors = ["#126b81","#cd5735","#7548a4","#2f8651"]
    weights = ctx.settings["weights"]
    ts = ctx.settings["thresholds"]
    heat,axes = plt.subplots(4,3,figsize=(17,14))
    for f in FOLD_IDS:
        folder = ctx.out/f"fold_{f}"
        table = ctx.grid[ctx.grid.outer==f]
        fixed = table[table.threshold==.5]
        picks = ctx.picks[f]
        fig,panels = plt.subplots(4,3,figsize=(15,14))
        fig.suptitle(f"Dış {f} • iç doğrulama • yıldız seçilen noktayı gösterir")
        for ax,key in zip(panels.flat,fields):
            ax.plot(fixed.pos_weight,fixed[key],".-",color=colors[0])
            for n,c in zip(NAMES[:2],colors):
                r = fixed[fixed.pos_weight==picks[n]["pos_weight"]].iloc[0]
                ax.scatter(r.pos_weight,r[key],marker="*",s=120,color=c,label=n,zorder=4)
            ax.set(xlabel="Pozitif ağırlık",ylabel=key)
            ax.legend(fontsize=7)
        for ax,keys in zip(panels.flat[7:10],[["recall","precision"],["macro_f1"],["FN","FP"]]):
            for n,c in zip(NAMES,colors):
                spec = picks[n]
                sub = table[table.pos_weight==spec["pos_weight"]]
                for j,k in enumerate(keys):
                    if n in ("18C","18D"):
                        ax.plot(sub.threshold,sub[k],color=c,ls=["-","--"][j],label=f"{n} {k}")
                    point = sub[sub.threshold==spec["threshold"]]
                    ax.scatter(point.threshold,point[k],color=c,s=90,marker="*",zorder=4)
            ax.set(xlabel="Karar eşiği",ylabel=" / ".join(keys))
            ax.legend(fontsize=7)
        roc,pr = panels.flat[10:]
        for n,c in zip(NAMES,colors):
            spec = picks[n]
            df = ctx.pred[f,spec["pos_weight"]]
            a,b,_ = roc_curve(df.true_label,df.probability)
            p,r,_ = precision_recall_curve(df.true_label,df.probability)
            m = score(df.true_label,df.probability>=spec["threshold"])
            roc.plot(a,b,label=n,color=c,alpha=.7)
            pr.plot(r,p,label=n,color=c,alpha=.7)
            roc.scatter(1-m["specificity"],m["recall"],marker="*",s=100,color=c,zorder=4)
            pr.scatter(m["recall"],m["precision"],marker="*",s=100,color=c,zorder=4)
        roc.set(xlabel="Yanlış pozitif oranı",ylabel="Duyarlılık",title="ROC")
        pr.set(xlabel="Duyarlılık",ylabel="Kesinlik",title="Kesinlik – duyarlılık")
        roc.legend()
        pr.legend()
        figure(fig,folder/"curves.png")
        for ax,k in zip(axes[f],fields[:3]):
            z = table.pivot(index="pos_weight",columns="threshold",values=k).loc[weights,ts]
            im = ax.imshow(z,aspect="auto",vmin=0,vmax=1,cmap="viridis")
            heat.colorbar(im,ax=ax,fraction=.04)
            step = max(1,len(ts)//8)
            ax.set(xticks=range(0,len(ts),step),xticklabels=ts[::step],
                   yticks=range(len(weights)),yticklabels=weights,title=f"Dış {f} • {k}",
                   xlabel="Eşik",ylabel="Ağırlık")
            marks = {}
            for n,spec in picks.items():
                xy = ts.index(spec["threshold"]),weights.index(spec["pos_weight"])
                marks[xy] = marks.get(xy,"")+n[-1]
            for (x,y),name in marks.items():
                ax.text(x,y,name,ha="center",va="center",fontsize=8,
                        bbox=dict(facecolor="white",alpha=.9,pad=1))
        fig,panels = plt.subplots((len(weights)+1)//2,2,figsize=(12,2.5*((len(weights)+1)//2)),squeeze=False)
        for ax,w in zip(panels.flat,weights):
            for i in range(ctx.settings["inner"]):
                h = next(h for h in ctx.hist if h.outer.iloc[0]==f and h.inner.iloc[0]==i and h.pos_weight.iloc[0]==w)
                ax.plot(h.epoch,h.train_loss,color=colors[i%4],label=f"İç {i}")
                ax.plot(h.epoch,h.val_loss,"--",color=colors[i%4])
            ax.set(title=f"Dış {f} • w={w:g} • eğitim düz, doğrulama kesikli",xlabel="Epok",ylabel="BCE")
            ax.legend(fontsize=7)
        figure(fig,folder/"loss.png")
    figure(heat,ctx.out/"threshold_heatmap.png")


def finals(ctx):
    ctx.outer,ctx.final_times = {},{}
    histories = list(ctx.hist)
    for f in FOLD_IDS:
        prepared = [None]
        by_weight = {}
        for name,spec in ctx.picks[f].items():
            w,t = spec["pos_weight"],spec["threshold"]
            if w not in by_weight:
                r = fit(ctx,f,None,w,ctx.plans[f],prepared,spec["epochs"])
                folder = location(ctx,f,None,w)
                df = pd.read_csv(folder/"predictions.csv",float_precision="round_trip")
                check(df.video_id.tolist()==[v["video_id"] for v in ctx.plans[f][1]]
                      and df.probability.between(0,1).all(),"Dış OOF farklı")
                by_weight[w] = df,r
                histories.append(pd.read_csv(folder/"history.csv").assign(outer=f,inner="final",pos_weight=w))
            df,r = by_weight[w]
            ctx.outer[f,name] = df[KEY].assign(drowsiness_probability=df.probability,
                                              predicted_label=(df.probability>=t).astype(int))
            ctx.final_times[f,name] = r["seconds"]
        write_json(ctx.out/f"fold_{f}/complete.json",dict(key=ctx.key,scenarios=ctx.picks[f]))
        progress(ctx,"final",f)
    write_csv(ctx.out/"training_history.csv",pd.concat(histories,ignore_index=True))


def metrics(df):
    return score(df.true_label,df.predicted_label) | ranking(df.true_label,df.drowsiness_probability)


def originals(ctx):
    result = {}
    for n in ("07","16"):
        source = SimpleNamespace(**vars(ctx))
        source.cfg = ctx.cfg07 if n=="07" else ctx.cfg
        source.signature = ctx.sig16
        df,t,_ = ref.collect(source,n)
        result[n] = (df,t,source.cfg.threshold)
    return result


def compare(ctx):
    data = originals(ctx)
    for n in NAMES:
        data[n] = (pd.concat([ctx.outer[f,n] for f in FOLD_IDS],ignore_index=True),None,None)
    rows,folds,drivers = [],[],[]
    wide = None
    fig,axes = plt.subplots(2,2,figsize=(9,7))
    for name,(df,t,threshold) in data.items():
        if name in NAMES:
            eye.confusion(axes.flat[NAMES.index(name)],df,name)
        frame = df[KEY].assign(**{f"probability_{name}":df.drowsiness_probability,
                                  f"prediction_{name}":df.predicted_label})
        wide = frame if wide is None else wide.merge(frame,on=KEY,validate="one_to_one")
        per = []
        for f,g in df.groupby("fold"):
            if name in NAMES:
                spec = ctx.picks[f][name]
                w,th,e = spec["pos_weight"],spec["threshold"],spec["epochs"]
                seconds = ctx.final_times[f,name]
            else:
                old = t[t.fold==f].iloc[0]
                w,th,e,seconds = 1.,threshold,int(old.best_epoch),old.seconds
            per.append(dict(model=name,fold=f,pos_weight=w,threshold=th,epochs=e,seconds=seconds,**metrics(g)))
        folds.extend(per)
        by = [dict(model=name,driver_id=k,clips=len(g),positive_rate=g.predicted_label.mean(),
                   **ref.metric(g)) for k,g in df.groupby("driver_id")]
        drivers.extend(by)
        tab = pd.DataFrame(per)
        rows.append(dict(model=name,fold_mean=tab.macro_f1.mean(),fold_sd=tab.macro_f1.std(ddof=1),
                         driver_mean=np.mean([r["macro_f1"] for r in by]),**metrics(df),
                         pos_weight=tab.pos_weight.tolist(),threshold=tab.threshold.tolist(),
                         seconds=tab.seconds.sum()))
    check(len(wide)==len(ctx.features) and wide.video_id.is_unique,"OOF kapsamı")
    figure(fig,ctx.out/"confusion_matrix.png")
    write_csv(ctx.out/"oof_predictions.csv",wide)
    write_csv(ctx.out/"fold_results.csv",folds)
    write_csv(ctx.out/"model_comparison.csv",rows)
    ctx.table = pd.DataFrame(rows).set_index("model")
    ctx.drivers = pd.DataFrame(drivers)
    show_table(ctx.table.reset_index())
    delta = ctx.table.loc[NAMES,["TP","FP","FN","macro_f1","recall","specificity"]]
    show_table(delta.sub(delta.loc["18A"]).reset_index())


def drivers(ctx):
    df = ctx.drivers
    write_csv(ctx.out/"driver_metrics.csv",df)
    ctx.focus = df[df.driver_id.isin(["S06","S10"])].sort_values(["driver_id","model"])
    show_table(ctx.focus)
    fig,axes = plt.subplots(2,2,figsize=(14,max(9,df.driver_id.nunique()*.8)))
    for ax,k,title in zip(axes.flat,["macro_f1","accuracy","recall","specificity"],
                           ["Makro F1","Doğruluk","Duyarlılık","Özgüllük"]):
        h = df.pivot(index="driver_id",columns="model",values=k).astype(float)
        ax.imshow(h,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(len(h.columns)),xticklabels=h.columns,yticks=range(len(h)),yticklabels=h.index,title=title)
        for (i,j),v in np.ndenumerate(h.values):
            ax.text(j,i,f"{v:.3f}" if np.isfinite(v) else "—",ha="center",va="center",
                    color="white" if v>.55 else "black")
    figure(fig,ctx.out/"driver_heatmap.png")
    changes,intervals = [],[]
    for n in NAMES[1:]:
        paired = df[df.model.isin(["18A",n])].copy()
        paired["model"] = paired.model.map({"18A":"07",n:"16"})
        lo,hi = ref.bootstrap(paired)
        intervals.append(dict(model=n,lower=lo,upper=hi))
        diff = {}
        for k in ("FN","FP","recall","macro_f1"):
            h = df.pivot(index="driver_id",columns="model",values=k)
            diff[k] = h[n]-h["18A"]
        changes.append(pd.DataFrame(diff).reset_index().assign(model=n))
    ctx.changes = pd.concat(changes,ignore_index=True)
    ctx.ci = pd.DataFrame(intervals).set_index("model")
    show_table(ctx.changes)
    show_table(ctx.ci.reset_index())
    write_csv(ctx.out/"driver_changes.csv",ctx.changes)
    write_csv(ctx.out/"bootstrap.csv",intervals)


def report(ctx):
    t = ctx.table.loc[NAMES]
    a,b,c,d = (t.loc[n] for n in NAMES)
    lines = ["18 • Ağırlıklı BCE ve karar eşiği",
             "07 ve 16 dış doğrulamada epok seçti. 18A–D seçimleri yalnız iç tahminlere dayanır.",
             "A referans, B yalnız ağırlık, C yalnız eşik, D ortak seçimdir.",
             f"18A {a.TP} uykulu klibi yakaladı, {a.FP} yanlış alarm verdi. Makro F1 {a.macro_f1:.4f}.",
             "Aşağıdaki değişimler 18A'ya göredir. Aralıklar birleşik Makro F1 farkı için eşleştirilmiş sürücü bootstrap %95 aralıklarıdır."]
    for n in NAMES[1:]:
        r = t.loc[n]
        sub = ctx.changes[ctx.changes.model==n]
        ci = ctx.ci.loc[n]
        lines.extend([f"{n} • yakalanan uykulu klip {r.TP-a.TP:+d}, yanlış alarm {r.FP-a.FP:+d}, "
                      f"Makro F1 {r.macro_f1-a.macro_f1:+.4f} [{ci.lower:+.4f}, {ci.upper:+.4f}], özgüllük {r.specificity-a.specificity:+.4f}.",
                      "FN azalan sürücüler " + (", ".join(sub[sub.FN<0].driver_id) or "yok"),
                      "FP artan sürücüler " + (", ".join(sub[sub.FP>0].driver_id) or "yok")])
    lines.append("En yüksek duyarlılık " + ", ".join(t[t.recall==t.recall.max()].index)+f" ({t.recall.max():.4f}).")
    equal = [g for _,g in t.groupby("TP") if len(g)>1]
    if not equal:
        lines.append("Eşit duyarlılıkta iki sonuç yok. Doğrudan yanlış alarm karşılaştırması yapılamaz.")
    for g in equal:
        lines.append(f"Duyarlılık {g.recall.iloc[0]:.4f} olan {', '.join(g.index)} arasında en az yanlış alarm "
                     f"{', '.join(g[g.FP==g.FP.min()].index)} ({g.FP.min()}).")
    lines.append(f"Yalnız ağırlık (B) eksi yalnız eşik (C) • yakalanan klip {b.TP-c.TP:+d}, "
                 f"yanlış alarm {b.FP-c.FP:+d}, Makro F1 {b.macro_f1-c.macro_f1:+.4f}.")
    if b.TP==c.TP and b.FP==c.FP:
        lines.append("Ağırlık ve eşik toplu hata sayılarında aynı sonucu verdi.")
    elif b.TP>=c.TP and b.FP<=c.FP:
        lines.append("Bu örneklemde ağırlık seçimi eşik seçimine üstün geldi.")
    elif c.TP>=b.TP and c.FP<=b.FP:
        lines.append("Bu örneklemde eşik seçimi ağırlık seçimine üstün geldi.")
    else:
        lines.append("Daha çok klip yakalayan yöntem daha çok yanlış alarm verdi. Tek bir üstün yöntem yok.")
    lines.extend(["Kısıtlar iç seçim içindir. Dış değerlendirmede aynı sınırlar garanti edilmez.",
                  "Ağırlıklı sigmoid skorları kalibre edilmiş olasılıklar olarak yorumlanamaz.",
                  "Bootstrap sabit OOF tahminlerini kullanır ve yeniden eğitim belirsizliğini içermez.",
                  f"İç eğitim toplamı {ctx.results.seconds.sum():.1f} sn. Paylaşılan nihai modellerin süreleri satırlarda tekrar eder.",
                  "Donanım değişti. Küçük sayısal farklar mümkündür." if ctx.changed else "Donanım değişimi kaydedilmedi.",
                  ctx.table.round(4).to_string(),"S06 ve S10",ctx.focus.round(4).to_string(index=False)])
    text = "\n".join(lines)
    tmp = ctx.out/"rapor.partial"
    tmp.write_text(text,encoding="utf8")
    tmp.replace(ctx.out/"sonuc_raporu.txt")
    progress(ctx,"complete",3)
    print(text,"\n",ctx.out)

