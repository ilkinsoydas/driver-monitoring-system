"""17–19 için sürücü bazlı geliştirme protokolü. Eski deneyler salt okunur."""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

import duration19 as att
import weighted18 as wb
from duration19 import (engine, eye, ref, FOLD_IDS, KEY, check, digest, read, file_sha,
                        write_csv, write_json, show_table, figure, hardware)

OLD = {17:"mediapipe_relative_ear_mar_optuna_v1",18:wb.RUN_ID,19:att.RUN_ID}
RUN = {k:v.removesuffix("_v1")+"_original_v2" for k,v in OLD.items()}
PARAMS = ("hidden_size","num_layers","dropout","learning_rate","weight_decay","batch_size","grad_clip")
EXPECTED = {
    "18A":([1.]*4,[.5]*4),
    "18B":([1.10,1.50,1.10,1.75],[.5]*4),
    "18C":([1.]*4,[.47,.48,.44,.48]),
    "18D":([1.10,1.50,1.,1.75],[.46,.49,.44,.50])}


@dataclass(frozen=True,kw_only=True)
class Config(ref.Config):
    def __post_init__(self):
        check(self.variant=="stacked_lstm" and self.input_size==4 and self.attention_dim is None
              and self.num_layers>=1 and self.hidden_size>0,"LSTM ayarları")


def audit(ctx,expected=1639):
    seen = []
    dev = set(ctx.features)
    held = {r["driver_id"] for r in ctx.audit.rows.values() if r["split"]=="test"}
    for f in FOLD_IDS:
        train,val = ctx.plans[f]
        tr,va = set(att.groups(train)),set(att.groups(val))
        assert tr.isdisjoint(va),f"Sürücü kesişimi {f}"
        check(tr.isdisjoint(va) and not (tr|va)&held,"Sürücü ayrımı")
        ids = [r["video_id"] for r in train+val]
        check(len(ids)==len(dev) and set(ids)==dev and all(
            ctx.audit.rows[v]["split"]=="train_val" for v in ids),"Geliştirme kapsamı")
        seen.extend(r["video_id"] for r in val)
        print(f"Fold {f} • eğitim {len(train)}, doğrulama {len(val)}",sorted(va))
    check(len(seen)==expected and sorted(seen)==sorted(dev),"OOF kapsamı")


def setup(project,metadata,number,device,settings,expected=1639):
    ctx = ref.setup(project,metadata)
    ctx.number,ctx.device,ctx.settings = number,device,settings
    ctx.old,ctx.out = ctx.base/OLD[number],ctx.base/RUN[number]
    ctx.out.mkdir(parents=True,exist_ok=True)
    ctx.cfg07 = ctx.cfg
    saved = read(ctx.roots["16"]/"config.json")
    check(saved["run_id"]==ref.RUN_ID and saved["channels"]==ref.CHANNELS
          and saved["source_07"]==ctx.saved[0]["data"] and saved["optimizer"]=="AdamW"
          and saved["loss"]=="BCEWithLogitsLoss","16 kaynağı farklı")
    ctx.cfg16 = ref.Config(**saved["config"])
    ctx.sig16 = saved["data"]
    for f in FOLD_IDS:
        c = read(ctx.roots["16"]/f"fold_{f}/config.json")
        check(c["protocol"]["config"]==saved["config"] and c["data"]==ctx.sig16
              and c["fold"]==f and c["split"]==digest(ctx.plans[f]),"16 ayrımı farklı")
    ctx.cfg = replace(ctx.cfg16,epochs=settings["epochs"],patience=settings["patience"],
                      threshold=.5,seed=settings["seed"])
    local = SimpleNamespace(**vars(ctx))
    local.out = ctx.out/"preparation"
    att.load_source(local)
    ctx.features,ctx.times,ctx.signature = local.features,local.times,local.signature
    audit(ctx,expected)
    if number!=19:
        zero = np.zeros((100,3),np.float32)
        ctx.prior = dict.fromkeys(ctx.features,zero)
    print("Yeni çalışma",ctx.out,asdict(ctx.cfg))
    return ctx


def motion_cache(ctx):
    # 19 v1 dosyası aynı veriden ve aynı formüllerden üretildiyse yalnız okunur.
    key = digest([ctx.signature,ctx.settings["scale"],ctx.settings["power"],file_sha(att.__file__)])
    folder = ctx.old/"feature_cache"/key
    path = folder/"motion.npz"
    if not (ctx.out/"feature_cache"/key/"motion.npz").exists() and path.is_file():
        try:
            check(read(folder/"manifest.json")["sha"]==file_sha(path),"Hareket özeti")
            with np.load(path,allow_pickle=False) as z:
                ids = sorted(ctx.features)
                check(z["video_id"].tolist()==ids,"Klip sırası")
                data = {k:z[k] for k in z.files if k!="video_id"}
            prior = np.stack([data[k] for k in att.PRIOR],axis=-1)
            check(prior.shape==(len(ids),100,3) and np.isfinite(prior).all()
                  and prior.min()>=0 and prior.max()<=1,"Hareket değerleri")
            ctx.motion_key,ctx.data,ctx.ids = key,data,ids
            ctx.index = {v:i for i,v in enumerate(ids)}
            ctx.prior = dict(zip(ids,prior))
            print("19 kayıtlı hareket özellikleri RAM’e alındı.")
            return
        except (OSError,ValueError,KeyError) as exc:
            print("Özellikler v2 içinde yeniden hazırlanacak",exc)
    att.feature_cache(ctx)


def inner_parts(ctx,f,count,seed):
    rows,outer = ctx.plans[f]
    split = StratifiedGroupKFold(n_splits=count,shuffle=True,random_state=seed)
    parts = []
    for i,j in split.split(rows,[r["true_label"] for r in rows],[r["driver_id"] for r in rows]):
        a,b = [rows[k] for k in i],[rows[k] for k in j]
        check(not set(att.groups(a))&set(att.groups(b)) and
              not set(att.groups(a+b))&set(att.groups(outer)) and
              all({r["true_label"] for r in p}=={0,1} for p in (a,b)),"İç ayrım")
        parts.append((a,b))
    return parts


def validate_source(ctx):
    path = ctx.old/"config.json"
    if not path.exists():
        return
    plan = read(path)
    check(plan["run_id"]==ctx.old.name and plan["data"]==ctx.signature,"v1 veri sürümü farklı")
    count = plan["settings"]["inner"]
    seed = plan["settings"].get("seed",ctx.cfg16.seed)
    # Yalnız ayrım özeti denetlenir. Bu yol model eğitmez.
    parts = {f:inner_parts(ctx,f,count,seed) for f in FOLD_IDS}
    check(digest([ctx.plans,parts])==plan["splits"],"v1 sürücü ayrımı farklı")


def params17(p):
    check(all(k in p and type(p[k]) in (float,int) and np.isfinite(p[k]) for k in PARAMS),"Eksik parametre")
    q = {k:p[k] for k in PARAMS}
    for k in ("hidden_size","num_layers","batch_size"):
        check(q[k]==int(q[k]) and q[k]>0,k)
        q[k]=int(q[k])
    check(0<=q["dropout"]<1 and q["learning_rate"]>0 and q["weight_decay"]>=0
          and q["grad_clip"]>0,"Geçersiz Optuna kaydı")
    return q


def old17(ctx,f):
    folder = ctx.old/f"fold_{f}"
    path = folder/"best_params.json"
    if path.exists():
        item = read(path)
        check(item.get("fold",f)==f,path)
        if all(k in item.get("params",item) for k in PARAMS):
            return params17(item.get("params",item))
    path = ctx.old/"experiment_18.json"
    if path.exists():
        for item in read(path)["folds"]:
            if item["fold"]==f:
                check(item["split"]==digest(ctx.plans[f]),path)
                return params17(item["params"])
    path = folder/"config.json"
    if path.exists():
        c = read(path)
        check(c["fold"]==f and c["kind"]=="best" and c["split"]==digest(ctx.plans[f]),path)
        return params17(c["protocol"]["config"])
    for path in (ctx.old/"best_params_all_folds.csv",folder/"trials.csv"):
        if path.exists():
            df = pd.read_csv(path,float_precision="round_trip")
            if "fold" in df:
                df = df[df.fold==f]
            else:
                if len(df)<ctx.settings["trials"]:
                    continue
                df = df[(df.status=="COMPLETE")&(df.outer==f)].sort_values("macro_f1",ascending=False,kind="stable")
            if len(df):
                return params17(df.iloc[0].to_dict())


def search17(ctx,f):
    import optuna17
    s = ctx.settings
    search = SimpleNamespace(**vars(ctx))
    search.out = ctx.out/"search"
    search.out.mkdir(parents=True,exist_ok=True)
    search.inner = {f:inner_parts(ctx,f,s["inner"],s["seed"])}
    search.baseline = {k:getattr(ctx.cfg16,k) for k in PARAMS}
    search.key = digest([ctx.key,search.inner,search.baseline,optuna17.SPACE])
    print("Yalnız dış eğitim sürücülerinde Optuna araması",f)
    _,chosen = optuna17.search_fold(search,f)
    return params17(chosen["best"]["params"])


def old18(ctx,f):
    folder = ctx.old/f"fold_{f}"
    path = folder/"best_parameters.json"
    records = read(path) if path.exists() else {}
    path = ctx.old/"best_parameters.json"
    if path.exists():
        for item in read(path)["folds"]:
            if item["fold"]==f:
                check(item["split"]==digest(ctx.plans[f]),path)
                records = item["scenarios"] | records
    if not all(n in records for n in wb.NAMES):
        path = ctx.old/"fold_results.csv"
        if path.exists():
            for row in pd.read_csv(path,float_precision="round_trip").to_dict("records"):
                if row["fold"]==f:
                    records.setdefault(row["model"],row)
    if not all(n in records for n in wb.NAMES):
        path = ctx.old/"threshold_results.csv"
        check(path.exists(),f"18 fold {f} seçim kayıtları eksik. Eski arşivi kontrol edin.")
        table = pd.read_csv(path,float_precision="round_trip")
        records = wb.choose(table[table.outer==f],read(ctx.old/"config.json")["settings"]) | records
    choices = {}
    for n,(weights,thresholds) in EXPECTED.items():
        row = records[n]
        w,t = float(row["pos_weight"]),float(row["threshold"])
        check(np.isfinite(w) and w>0 and 0<t<1,n)
        if (w,t)!=(weights[f],thresholds[f]):
            print(f"Fold {f} {n} beklenen {(weights[f],thresholds[f])}, kayıtlı {(w,t)} kullanılacak.")
        choices[n] = dict(pos_weight=w,threshold=t)
    return choices


def configure(ctx,enabled=None,search_fn=None):
    plan = dict(run_id=ctx.out.name,protocol="original_validation_macro_f1",data=ctx.signature,
                splits=[digest(ctx.plans[f]) for f in FOLD_IDS],config=asdict(ctx.cfg),
                settings=ctx.settings,code={p.name:file_sha(p) for p in Path(__file__).parent.glob("*.py")})
    path = ctx.out/"config.json"
    if path.exists():
        check(read(path)==plan,"v2 ayarları, kodu veya ayrımı uyumsuz")
    else:
        write_json(path,plan)
    ctx.key = digest(plan)
    ctx.names = {17:["17"],18:wb.NAMES,19:[n for n in att.NAMES if not enabled or enabled[n]]}[ctx.number]
    check(ctx.names,"En az bir koşu seçin")
    ctx.specs = {}
    checked = False
    for f in FOLD_IDS:
        path = ctx.out/f"selection_{f}.json"
        if ctx.number==19:
            specs = {n:dict(pos_weight=1.,threshold=.5) for n in ctx.names}
        elif path.exists():
            prev = read(path)
            check(prev["key"]==ctx.key and prev["fold"]==f,path)
            specs = prev["choices"]
        else:
            reuse = ctx.settings.get("reuse",True)
            if reuse and not checked:
                validate_source(ctx)
                checked = True
            if ctx.number==17:
                p = old17(ctx,f) if reuse else None
                if p is None:
                    p = (search_fn or search17)(ctx,f)
                specs = {"17":dict(pos_weight=1.,threshold=.5,params=p)}
            else:
                specs = old18(ctx,f)
            write_json(path,dict(key=ctx.key,fold=f,choices=specs))
        ctx.specs[f]=specs
        print("Fold",f,specs)
    write_json(ctx.out/"best_parameters.json",dict(run_id=ctx.out.name,folds=ctx.specs))


def jobs(ctx,f):
    grouped = defaultdict(dict)
    for n,s in ctx.specs[f].items():
        group = f"weight_{s['pos_weight']}" if ctx.number==18 else n
        grouped[group][n]=s
    return grouped


def track(state,row,model,patience):
    if state["stopped"]:
        return
    state["history"].append(row)
    if row["macro_f1"]>state["best"]:
        state.update(best=row["macro_f1"],epoch=row["epoch"],counter=0,
                     weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    else:
        state["counter"]+=1
    state["stopped"] = state["counter"]>=patience


def evaluate(model,pack,cfg,device,loss_fn):
    x,y,prior = pack
    model.eval()
    with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=cfg.amp and device.type=="cuda"):
        out = [att.forward(model,a.to(device),b.to(device))
               for a,b in zip(x.split(cfg.batch_size),prior.split(cfg.batch_size))]
        logits = torch.cat([r[0] for r in out])
        prob = logits.float().sigmoid().cpu().numpy().astype(float)
        weights = None if out[0][1] is None else torch.cat([r[1] for r in out]).cpu().numpy()
        loss = loss_fn(logits,y.to(device)).item()
    check(np.isfinite(prob).all() and np.isfinite(loss),"Sonlu olmayan doğrulama")
    return loss,prob,weights


def fit(ctx,f,group,specs,cache):
    first = next(iter(specs.values()))
    cfg = Config(**(asdict(ctx.cfg) | first.get("params",{})))
    device = ctx.device
    folder = ctx.out/f"fold_{f}"/group
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(run=ctx.key,fold=f,group=group,choices=specs,config=asdict(cfg),
                    split=digest(ctx.plans[f]))
    key = digest(identity)
    done = folder/"complete.json"
    if done.exists():
        marker = read(done)
        check(marker["key"]==key,done)
        if all((folder/p).is_file() and file_sha(folder/p)==sha for p,sha in marker["files"].items()):
            print(f"Fold {f} {group} tamamlanmış, atlandı.")
            return
    saved = att.recover(folder,key)
    if not cache:
        cache.extend(att.prepare(ctx,ctx.plans[f]))
    (x,y,pri),val,scale = cache
    write_json(folder/"config.json",identity)
    write_json(folder/"feature_scaler.json",scale)
    engine.seed_everything(cfg.seed+f)
    model = (att.Attention(cfg,group,ctx.settings["dim"]) if ctx.number==19
             else engine.TemporalHead(cfg)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    w = first["pos_weight"]
    loss_fn = torch.nn.BCEWithLogitsLoss() if w==1 else wb.criterion(w,device)
    amp_on = cfg.amp and device.type=="cuda"
    amp = torch.amp.GradScaler("cuda",enabled=amp_on)
    states = {n:dict(best=-1.,epoch=0,counter=0,stopped=False,history=[]) for n in specs}
    seq = 0
    if saved:
        seq,states = saved["seq"],saved["progress"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if amp_on and saved["amp"]:
            amp.load_state_dict(saved["amp"])
        rng = saved["rng"]
        if device.type=="cpu":
            rng["cuda"]=[]
        engine.restore_rng(rng)
        del saved
        print(f"Fold {f} {group} • kayıtlı epok {seq}")
    targets = val[1].cpu().numpy()
    for epoch in range(seq+1,cfg.epochs+1):
        if all(st["stopped"] for st in states.values()):
            break
        start = time.monotonic()
        order = {}
        engine.new_epoch(order,epoch,len(x),cfg,f)
        model.train()
        total = 0.
        for ix in torch.tensor(order["order"],device=x.device).split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp_on):
                logits,_ = att.forward(model,x[ix].to(device),pri[ix].to(device))
                loss = loss_fn(logits,y[ix].to(device))
            check(torch.isfinite(loss).item(),"Eğitim kaybı sonlu değil")
            amp.scale(loss).backward()
            amp.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=not amp_on)
            amp.step(optimizer)
            amp.update()
            total += loss.item()*len(ix)
        vl,prob,_ = evaluate(model,val,cfg,device,loss_fn)
        alpha = model.coefficients() if ctx.number==19 else {}
        messages = []
        for n,state in states.items():
            if state["stopped"]:
                continue
            t = specs[n]["threshold"]
            row = dict(epoch=epoch,train_loss=total/len(x),val_loss=vl,threshold=t,**alpha,
                       **att.score(targets,prob>=t))
            track(state,row,model,cfg.patience)
            messages.append(f"{n} F1 {state['history'][-1]['macro_f1']:.4f} "
                            f"R {row['recall']:.4f} FN {row['FN']} FP {row['FP']} "
                            f"en iyi {state['epoch']} sabır {state['counter']}/{cfg.patience}")
        for st in states.values():
            if st["history"][-1]["epoch"]==epoch:
                st["history"][-1]["seconds"] = time.monotonic()-start
        engine.atomic_checkpoint(folder/f"resume_{epoch%2}.pt",dict(key=key,seq=epoch,model=model.state_dict(),
            optimizer=optimizer.state_dict(),amp=amp.state_dict(),rng=engine.rng_state(),progress=states))
        print(f"Fold {f} epok {epoch} • eğitim {total/len(x):.4f} doğrulama {vl:.4f} | "
              +" | ".join(messages),{k:round(v,3) for k,v in alpha.items()},flush=True)
    files = ["feature_scaler.json","config.json"]
    for n,st in states.items():
        d = folder/n
        d.mkdir(exist_ok=True)
        path = d/"best_model.pt"
        engine.atomic_checkpoint(path,dict(identity=identity,scenario=n,model=st["weights"],epoch=st["epoch"],
                                           threshold=specs[n]["threshold"],macro_f1=st["best"]))
        best = torch.load(path,map_location="cpu",weights_only=False)
        model.load_state_dict(best["model"])
        vl,p,attention = evaluate(model,val,cfg,device,loss_fn)
        df = pd.DataFrame(ctx.plans[f][1]).assign(fold=f,drowsiness_probability=p,
                                                   predicted_label=(p>=best["threshold"]).astype(int))
        metrics = att.metrics(df)
        check(np.isclose(metrics["macro_f1"],st["best"]),f"En iyi epok yeniden üretilemedi {n}/{f}")
        row = st["history"][st["epoch"]-1]
        result = dict(model=n,fold=f,best_epoch=st["epoch"],train_loss=row["train_loss"],val_loss=vl,
                      pos_weight=w,threshold=best["threshold"],parameters=sum(p.numel() for p in model.parameters()),
                      seconds=sum(r["seconds"] for r in st["history"]),**metrics)
        if attention is not None:
            check(np.allclose(attention.sum(1),1.,atol=1e-5),"Dikkat ağırlıkları")
            result.update(model.coefficients(),mean_max_attention=float(attention.max(1).mean()),
                          mean_entropy=float(-(attention*np.log(attention.clip(1e-10))).sum(1).mean()))
            tmp = d/"attention.partial"
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,video_id=np.array(df.video_id.tolist()),weights=attention)
            tmp.replace(d/"attention.npz")
            files.append(f"{n}/attention.npz")
        write_json(d/"validation_metrics.json",result)
        write_csv(d/"validation_predictions.csv",df)
        write_csv(d/"training_history.csv",st["history"])
        files.extend(f"{n}/{k}" for k in ("best_model.pt","validation_metrics.json",
                                           "validation_predictions.csv","training_history.csv"))
    write_json(done,dict(key=key,files={k:file_sha(folder/k) for k in files},completed=att.now()))


def train(ctx):
    total = sum(len(jobs(ctx,f)) for f in FOLD_IDS)
    print("Nihai eğitim sayısı",total)
    for f in FOLD_IDS:
        cache = []
        for group,specs in jobs(ctx,f).items():
            fit(ctx,f,group,specs,cache)
        del cache


def nested_table(ctx):
    path = ctx.old/"oof_predictions.csv"
    if not path.exists():
        print("Önceki birleşik tahmin kaydı bulunamadı.")
        return
    old = pd.read_csv(path,float_precision="round_trip")
    check(old.video_id.is_unique and old[KEY].sort_values("video_id").to_dict("records")==
          ctx.wide[KEY].sort_values("video_id").to_dict("records"),"Eski OOF kapsamı farklı")
    rows = []
    for n in ctx.names:
        if "prediction_"+n not in old:
            continue
        df = old.assign(predicted_label=old["prediction_"+n],drowsiness_probability=old["probability_"+n])
        check(df.predicted_label.isin([0,1]).all() and df.drowsiness_probability.between(0,1).all(),n)
        scores = [att.metrics(g)["macro_f1"] for _,g in df.groupby("fold")]
        prev = dict(fold_mean=np.mean(scores),fold_sd=np.std(scores,ddof=1),**att.metrics(df))
        new = {k:ctx.table.loc[n,k] for k in prev}
        rows.extend([dict(model=n,protocol="nested v1",**prev),dict(model=n,protocol="orijinal v2",**new),
                     dict(model=n,protocol="v2 − v1",**{k:new[k]-v for k,v in prev.items()})])
    if rows:
        ctx.previous = pd.DataFrame(rows)
        write_csv(ctx.out/"nested_comparison.csv",rows)
        show_table(ctx.previous)


def compare(ctx):
    results,hist,drivers = [],[],[]
    ctx.frames,ctx.weights = {},{}
    for n,cfg in (("07",ctx.cfg07),("16",ctx.cfg16)):
        src = SimpleNamespace(**vars(ctx))
        src.cfg,src.signature = cfg,ctx.sig16
        df,t,h = ref.collect(src,n)
        ctx.frames[n] = df
        hist.append(h.assign(model=n))
        for row in t.to_dict("records"):
            results.append(row | att.metrics(df[df.fold==row["fold"]]) | dict(model=n,threshold=cfg.threshold,pos_weight=1.))
    for n in ctx.names:
        frames = []
        ctx.weights[n]={}
        for f in FOLD_IDS:
            group = next(g for g,s in jobs(ctx,f).items() if n in s)
            d = ctx.out/f"fold_{f}"/group/n
            result = read(d/"validation_metrics.json")
            results.append(result)
            df = pd.read_csv(d/"validation_predictions.csv",float_precision="round_trip")
            frames.append(df)
            h = pd.read_csv(d/"training_history.csv").assign(model=n,fold=f)
            check(int(h.loc[h.macro_f1.idxmax(),"epoch"])==result["best_epoch"],d)
            hist.append(h)
            if ctx.number==19:
                with np.load(d/"attention.npz",allow_pickle=False) as z:
                    check(df.video_id.tolist()==z["video_id"].tolist(),d)
                    ctx.weights[n].update(zip(z["video_id"].tolist(),z["weights"]))
        ctx.frames[n] = pd.concat(frames,ignore_index=True)
    table = pd.DataFrame(results)
    history = pd.concat(hist,ignore_index=True)
    write_csv(ctx.out/"training_history.csv",history)
    write_csv(ctx.out/"fold_results.csv",table)
    show_table(table[["model","fold","best_epoch","train_loss","val_loss","macro_f1","accuracy",
                     "precision","recall","specificity","F1","F2","roc_auc","pr_auc","TP","TN","FP","FN","seconds"]])
    summaries,wide = [],None
    for n,df in ctx.frames.items():
        t = table[table.model==n]
        part = df[KEY].assign(**{"prediction_"+n:df.predicted_label,"probability_"+n:df.drowsiness_probability})
        wide = part if wide is None else wide.merge(part,on=KEY,validate="one_to_one")
        by = [dict(model=n,driver_id=k,clips=len(g),positive_rate=g.predicted_label.mean(),
                   **ref.metric(g)) for k,g in df.groupby("driver_id")]
        drivers.extend(by)
        summaries.append(dict(model=n,fold_mean=t.macro_f1.mean(),fold_sd=t.macro_f1.std(ddof=1),
                              driver_mean=np.mean([r["macro_f1"] for r in by]),**att.metrics(df),seconds=t.seconds.sum()))
    check(len(wide)==len(ctx.features),"OOF kapsamı")
    ctx.wide,ctx.drivers,ctx.table = wide,pd.DataFrame(drivers),pd.DataFrame(summaries).set_index("model")
    write_csv(ctx.out/"oof_predictions.csv",wide)
    write_csv(ctx.out/"model_comparison.csv",summaries)
    show_table(ctx.table.reset_index())
    if ctx.number==19:
        alpha = table[table.model.isin(ctx.names)].reindex(columns=["model","fold","parameters",*att.ALPHA,
                                      "mean_max_attention","mean_entropy"])
        write_csv(ctx.out/"alpha_by_fold.csv",alpha)
        show_table(alpha)
    fig,axes = plt.subplots((len(ctx.frames)+3)//4,4,figsize=(15,4*((len(ctx.frames)+3)//4)),squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax,(n,df) in zip(axes.flat,ctx.frames.items()):
        ax.set_visible(True)
        eye.confusion(ax,df,n)
    figure(fig,ctx.out/"confusion_matrix.png")
    for n in ctx.names:
        fig,axes = plt.subplots(2,2,figsize=(11,6))
        for f,ax in enumerate(axes.flat):
            h = history[(history.model==n)&(history.fold==f)]
            epoch = table[(table.model==n)&(table.fold==f)].best_epoch.iloc[0]
            ax.plot(h.epoch,h.train_loss,label="Eğitim")
            ax.plot(h.epoch,h.val_loss,label="Doğrulama")
            ax.axvline(epoch,ls="--",color="black",label=f"En iyi {epoch}")
            ax.set(title=f"{n} • fold {f}",xlabel="Epok",ylabel="Kayıp")
            ax.legend(fontsize=8)
        figure(fig,ctx.out/f"loss_{n}.png")
    nested_table(ctx)


def drivers(ctx):
    att.drivers(ctx)
    pairs = {17:[("16","17","Optuna")],
             18:[("18A",n,k) for n,k in zip(wb.NAMES[1:],["Ağırlık","Eşik","Ortak seçim"])],
             19:[("16","19A","Standart dikkat")]}[ctx.number]
    for a,b,title in pairs:
        if b not in ctx.frames:
            continue
        part = ctx.drivers[ctx.drivers.model.isin([a,b])].copy()
        part["model"] = part.model.map({a:"07",b:"16"})
        lo,hi = ref.bootstrap(part)
        delta = ctx.table.loc[b]-ctx.table.loc[a]
        ctx.changes.insert(0,dict(effect=title,pair=f"{a} → {b}",lo=lo,hi=hi,
                           **{k:delta[k] for k in ("macro_f1","recall","specificity","FN","FP")}))
    if ctx.changes:
        write_csv(ctx.out/"changes.csv",ctx.changes)
        show_table(pd.DataFrame(ctx.changes))
    if ctx.number in (17,18):
        base = "16" if ctx.number==17 else "18A"
        rows = []
        for n in ctx.names:
            if n==base:
                continue
            diffs = {}
            for key in ["macro_f1","recall","FN","FP"]:
                z = ctx.drivers.pivot(index="driver_id",columns="model",values=key)
                diffs[key] = z[n]-z[base]
            rows.append(pd.DataFrame(diffs).reset_index().assign(model=n,reference=base))
        write_csv(ctx.out/"driver_changes.csv",pd.concat(rows,ignore_index=True))


def report(ctx):
    lines = [f"{ctx.number} • Orijinal dört fold geliştirme sonuçları",
             "Doğrulama verisi her epokta kullanıldı. En yüksek doğrulama Makro F1 değerinin ilk epoku seçildi.",
             "Bunlar geliştirme sonuçlarıdır. Bağımsız test performansı ölçülmedi.",
             "Fold ortalaması ± örnek standart sapması ve birleşik Makro F1"]
    for n,r in ctx.table.iterrows():
        lines.append(f"{n} • {r.fold_mean:.4f} ± {r.fold_sd:.4f} • birleşik {r.macro_f1:.4f}")
    for r in ctx.changes:
        lines.append(f"{r['pair']} • {r['effect']} • Makro F1 {r['macro_f1']:+.4f}, "
                     f"%95 aralık [{r['lo']:+.4f}, {r['hi']:+.4f}], duyarlılık {r['recall']:+.4f}, "
                     f"özgüllük {r['specificity']:+.4f}, FN {r['FN']:+.0f}, FP {r['FP']:+.0f}.")
    lines.append("Aralıklar 10.000 eşleştirilmiş sürücü örneklemesine dayanır. Epok seçimi ve yeniden eğitim belirsizliği dahil değildir.")
    if ctx.number==18:
        lines.append("Aynı ağırlığı paylaşan senaryolar için süreler ortaktır ve toplanmamalıdır.")
    if ctx.number==19:
        lines.extend(ctx.activity)
        lines.append("Esneme ve konuşma skorları deneysel adaylardır. Dikkat nedensel açıklama sunmaz.")
    if hasattr(ctx,"previous"):
        lines.extend(["Önceki iç seçimli sonuçlarla karşılaştırma. v1 dış doğrulamayla epok seçmedi.",
                      ctx.previous.round(4).to_string(index=False)])
    lines.extend([ctx.table.round(4).to_string(),"S06 ve S10",ctx.focus.round(4).to_string(index=False)])
    tmp = ctx.out/"report.partial"
    tmp.write_text("\n".join(lines),encoding="utf8")
    tmp.replace(ctx.out/"sonuc_raporu.txt")
    print("\n".join(lines),"\n",ctx.out)

