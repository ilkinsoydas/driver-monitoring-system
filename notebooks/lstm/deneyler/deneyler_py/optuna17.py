"""Deney 17. İç arama ve sabit süreli dış eğitim ayrı yürütülür."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.trial import TrialState
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, auc, fbeta_score
from sklearn.model_selection import StratifiedGroupKFold
import torch

import relative_mar as ref
from relative_mar import (engine, eye, check, read, digest, write_json, write_csv,
                          file_sha, FOLD_IDS, show_table, figure, KEY)
from baseline_model import sampler_seed

RUN_ID = "mediapipe_relative_ear_mar_optuna_v1"
EXPECTED = dict(hidden_size=64,num_layers=2,dropout=.30,learning_rate=.001,
                weight_decay=.0001,batch_size=32,grad_clip=1.)
SPACE = dict(hidden_size=[16,32,64,128],num_layers=[1,2,3],dropout=[.10,.60,.05],
             learning_rate=[.0001,.005],weight_decay=[.000001,.01],
             batch_size=[16,32,64,128],grad_clip=[.5,1.,2.])
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True,kw_only=True)
class SearchConfig(ref.Config):
    def __post_init__(self):
        check(self.variant=="stacked_lstm" and self.input_size==4 and self.num_layers>=1
              and self.hidden_size>0 and self.attention_dim is None, "LSTM ayarları")


def setup(project,metadata,settings,device):
    ctx = ref.setup(project,metadata)
    ctx.device,ctx.settings = device,settings
    ctx.out = ctx.base/RUN_ID
    ctx.out.mkdir(exist_ok=True,parents=True)
    saved = read(ctx.roots["16"]/"config.json")
    check(saved["run_id"]==ref.RUN_ID and saved["channels"]==ref.CHANNELS
          and saved["source_07"]==ctx.saved[0]["data"],"16 veri veya kanal uyuşmazlığı")
    ctx.baseline = {k:saved["config"][k] for k in EXPECTED}
    for f in FOLD_IDS:
        c = read(ctx.roots["16"]/f"fold_{f}/config.json")
        check(c["protocol"]["config"]==saved["config"] and c["data"]==saved["data"]
              and c["split"]==digest(ctx.plans[f]),f"16 fold {f} farklı")
    print("16 gerçek başlangıç ayarları",ctx.baseline)
    print("Farklar (beklenen, kayıtlı)",{k:[v,ctx.baseline[k]] for k,v in EXPECTED.items()
                                        if ctx.baseline[k]!=v} or "yok")
    check(settings["optimizer"]=="AdamW" and settings["loss"]=="BCEWithLogitsLoss"
          and settings["pos_weight"]==1 and settings["input_size"]==4,"Sabit mimari ve kayıp gerekli")
    # 16 yükleyicisinin tüm yazılarını 17 içindeki ayrı hazırlık dizinine yönlendir.
    local = SimpleNamespace(**vars(ctx))
    local.out = ctx.out/"preparation"
    ref.load(local)
    ctx.features,ctx.signature = local.features,local.signature
    ctx.reference_config = saved["config"]
    return ctx


def config(ctx,params):
    s = ctx.settings
    return SearchConfig(variant="stacked_lstm",input_size=s["input_size"],epochs=s["epochs"],
                        seed=s["seed"],patience=s["patience"],threshold=s["threshold"],**params)


def groups(rows):
    return sorted({r["driver_id"] for r in rows})


def distribution(f,i,name,rows):
    n = sum(r["true_label"] for r in rows)
    check(0<n<len(rows),f"Tek sınıf {f}/{i}/{name}")
    return dict(outer=f,inner=i,part=name,drivers=" ".join(groups(rows)),awake=len(rows)-n,drowsy=n)


def nested(ctx):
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
    plan = dict(run_id=RUN_ID,data=ctx.signature,settings=ctx.settings,space=SPACE,baseline=ctx.baseline,
                splits=digest([ctx.plans,ctx.inner]),optuna=optuna.__version__,torch=str(torch.__version__),
                numpy=np.__version__,sklearn=sklearn.__version__,device=ctx.device.type,
                code={p.name:file_sha(p) for p in Path(__file__).parent.glob("*.py")})
    path = ctx.out/"config.json"
    if path.exists():
        check(read(path)==plan,"Ayar, veri, kod veya ortam farklı. Eski çalışma korunuyor.")
    else:
        write_json(path,plan)
    ctx.key = digest(plan)
    write_csv(ctx.out/"splits.csv",stats)
    show_table(pd.DataFrame(stats))


def scaled(ctx,parts):
    bundles = [(SimpleNamespace(dataset=p),p) for p in parts]
    datasets,scaler,_,_ = engine.prepare_features(ctx.features,bundles)
    train,val = [engine.LandmarkSequences(d) for d in datasets]
    extra = ctx.cfg.extend_sequences(train,val,ctx.features)
    return train,val,dict(ear_mar=scaler,**extra)


def tensors(ctx,f):
    cache = []
    for i,parts in enumerate(ctx.inner[f]):
        a,b,scale = scaled(ctx,parts)
        def pack(ds):
            x = torch.stack([ds.landmarks[r["video_id"]] for r in ds.ordered])
            y = torch.tensor([r["true_label"] for r in ds.ordered],dtype=torch.float32)
            return x.to(ctx.device),y.to(ctx.device)
        cache.append((pack(a),pack(b)))
    if ctx.device.type=="cuda":
        print(f"GPU ayrılan {torch.cuda.memory_allocated()/2**20:.1f} MiB")
    return cache


def suggest(trial):
    p = {}
    for k,args in SPACE.items():
        if k=="dropout":
            p[k] = trial.suggest_float(k,*args[:2],step=args[2])
        elif k in ("learning_rate","weight_decay"):
            p[k] = trial.suggest_float(k,*args,log=True)
        else:
            p[k] = trial.suggest_categorical(k,args)
    return p


def clock(seconds):
    s = int(seconds)
    return f"{s//3600:02}:{s//60%60:02}:{s%60:02}"


def inner_fit(ctx,f,i,pair,params,progress):
    cfg = config(ctx,params)
    engine.seed_everything(cfg.seed+f)
    model = engine.TemporalHead(cfg).to(ctx.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    (x,y),(vx,vy) = pair
    start = time.monotonic()
    best = None
    for epoch in range(1,cfg.epochs+1):
        g = torch.Generator().manual_seed(sampler_seed(cfg,f,epoch))
        order = torch.randperm(len(x),generator=g).to(ctx.device)
        model.train()
        total = torch.zeros((),device=ctx.device)
        for ix in order.split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[ix]),y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip,error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()*len(ix)
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in vx.split(cfg.batch_size)])
            pred = logits.sigmoid()>=cfg.threshold
            pos = vy.bool()
            tl,vl,tp,tn,fp,fn = torch.stack([total/len(x),loss_fn(logits,vy),
                    (pred&pos).sum(),(~pred&~pos).sum(),(pred&~pos).sum(),(~pred&pos).sum()]).tolist()
        check(np.isfinite([tl,vl]).all(),"Sonlu olmayan kayıp")
        score = tp/(2*tp+fn+fp)+tn/(2*tn+fn+fp)
        recall = tp/(tp+fn)
        if best is None or score>best["macro_f1"]:
            best = dict(inner=i,best_epoch=epoch,macro_f1=score,recall=recall,
                        precision=tp/max(1,tp+fp),specificity=tn/(tn+fp),FN=int(fn),FP=int(fp),
                        train_loss=tl,val_loss=vl)
        progress(i,epoch,tl,vl,score,recall,best["macro_f1"])
        if epoch-best["best_epoch"]>=cfg.patience:
            break
    return best | dict(seconds=time.monotonic()-start,epochs=epoch)


def save_study(folder,state):
    state.seq += 1
    payload = pickle.dumps(state,protocol=5)
    path = folder/f"optuna_study_{state.seq%2}.pkl"
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        stream.write(hashlib.sha256(payload).digest()+payload)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def restore(ctx,f,folder):
    # Yalnızca bu çalışmanın güvenilen Drive dizinindeki yerel yedekler.
    files = list(folder.glob("optuna_study_*.pkl"))
    valid = []
    for path in files:
        try:
            blob = path.read_bytes()
            check(hashlib.sha256(blob[32:]).digest()==blob[:32],"Sağlama hatası")
            state = pickle.loads(blob[32:])
        except Exception as exc:
            print("Geçersiz yedek",path,exc)
            continue
        check(state.key==(ctx.key,f),"Study kimliği uyuşmuyor")
        valid.append(state)
    if valid:
        return max(valid,key=lambda s:s.seq)
    check(not files and not (folder/"trials.csv").exists(),"Geçerli yedek yok. Kayıtlar korunuyor.")
    study = optuna.create_study(direction="maximize",study_name=f"{RUN_ID}_{f}",
            sampler=optuna.samplers.TPESampler(seed=ctx.settings["seed"]),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=ctx.settings["startup"]))
    study.enqueue_trial(ctx.baseline)
    return SimpleNamespace(key=(ctx.key,f),seq=0,study=study,active=None,rows=[],inner=[],errors=[])


def export(folder,state):
    write_csv(folder/"trials.csv",state.rows)
    write_csv(folder/"inner_fold_results.csv",state.inner)
    write_json(folder/"failures.json",state.errors)


def select(state,f):
    def spec(number):
        row = next(r for r in state.rows if r["trial"]==number)
        records = [r for r in state.inner if r["trial"]==number]
        return dict(fold=f,trial=number,params={k:row[k] for k in SPACE},
                    epochs=int(np.median([r["best_epoch"] for r in records])),
                    inner_macro_f1=row["macro_f1"],inner_sd=row["sd"])
    return dict(best=spec(state.study.best_trial.number),control=spec(0))


def search_fold(ctx,f):
    folder = ctx.out/f"fold_{f}"
    folder.mkdir(exist_ok=True)
    budget = ctx.settings["trials"]
    state = restore(ctx,f,folder)
    study = state.study
    cache = None
    if state.rows or state.inner:
        export(folder,state)
    print(f"Dış fold {f} • bütçe {len(state.rows)}/{budget} • yedek {state.seq}")
    start = time.monotonic()
    last = start
    def counts():
        return sum(r["status"]=="COMPLETE" for r in state.rows)
    def eta():
        elapsed = sum(r["seconds"] for r in state.rows)
        return clock(elapsed*(budget-len(state.rows))/len(state.rows)) if state.rows else "hesaplanıyor"
    while len(state.rows)<budget:
        if cache is None:
            cache = tensors(ctx,f)
        if state.active is None:
            trial = study.ask()
            params = suggest(trial)
            if trial.number==0:
                check(all(np.isclose(params[k],v) for k,v in ctx.baseline.items()),"Başlangıç ayarı farklı")
                params = ctx.baseline.copy()
            state.active = (trial,params)
            save_study(folder,state)
        trial,params = state.active
        number = trial.number
        records = [r for r in state.inner if r["trial"]==number]
        prefix = f"Dış {f} | Trial {number+1:02}/{budget}"
        print(prefix," ".join(f"{k}={v:.5g}" for k,v in params.items()),flush=True)
        def live(i,e,tl,vl,score,recall,best):
            nonlocal last
            now = time.monotonic()
            if now-last>=20 or (e==1 and i==0 and number==0):
                print(f"{prefix} | İç {i} Epok {e} | Eğitim {tl:.4f} Doğrulama {vl:.4f} "
                      f"F1 {score:.4f} Recall {recall:.4f} İç en iyi {best:.4f} | "
                      f"Tam {counts()} Budanan {len(state.rows)-counts()} | "
                      f"Geçen {clock(now-start)} Kalan {eta()}",flush=True)
                last = now
        pruned = False
        for i in range(len(records),len(cache)):
            try:
                result = inner_fit(ctx,f,i,cache[i],params,live)
            except Exception as exc:
                state.errors.append(dict(trial=number,inner=i,error=str(exc),status="RETRY"))
                save_study(folder,state)
                export(folder,state)
                raise
            result.update(outer=f,trial=number)
            state.inner.append(result)
            records.append(result)
            trial.report(float(np.mean([r["macro_f1"] for r in records])),step=i+1)
            pruned = i+1<len(cache) and number>0 and trial.should_prune()
            if pruned or i+1==len(cache):
                break
            save_study(folder,state)
            write_csv(folder/"inner_fold_results.csv",state.inner)
        means = {k:float(np.mean([r[k] for r in records])) for k in
                 ("macro_f1","recall","precision","specificity")}
        value = means["macro_f1"]
        status = TrialState.PRUNED if pruned else TrialState.COMPLETE
        study.tell(trial,None if pruned else value,state=status)
        row = dict(trial=number,outer=f,**params,**means,status=status.name,
                   sd=float(np.std([r["macro_f1"] for r in records],ddof=1)) if len(records)>1 else None,
                   FN=sum(r["FN"] for r in records),FP=sum(r["FP"] for r in records),
                   seconds=sum(r["seconds"] for r in records),pruned_after=len(records) if pruned else None)
        for r in records:
            row[f"epoch_{r['inner']}"] = r["best_epoch"]
            row[f"f1_{r['inner']}"] = r["macro_f1"]
        state.rows.append(row)
        state.active = None
        save_study(folder,state)
        if len(state.rows)==budget:
            # Tamamlanan çalışmanın iki kopyası da son denemeyi içersin.
            save_study(folder,state)
        export(folder,state)
        end = records[-1]
        print(f"{prefix} | İç {end['inner']} en iyi epok {end['best_epoch']} "
              f"kayıp {end['train_loss']:.4f}/{end['val_loss']:.4f} | "
              f"{status.name} F1 {value:.4f} Recall {means['recall']:.4f} "
              f"En iyi {study.best_value:.4f} | Tam {counts()} Budanan {len(state.rows)-counts()} | "
              f"{row['seconds']:.1f} sn Geçen {clock(time.monotonic()-start)} Kalan {eta()}",flush=True)
    chosen = select(state,f)
    write_json(folder/"best_params.json",chosen["best"])
    write_json(folder/"control_params.json",chosen["control"])
    return state,chosen


def search(ctx):
    ctx.studies,ctx.choices = {},{}
    for f in FOLD_IDS:
        ctx.studies[f],ctx.choices[f] = search_fold(ctx,f)
        if ctx.device.type=="cuda":
            torch.cuda.empty_cache()


def best_table(ctx):
    rows = []
    for f in FOLD_IDS:
        item = ctx.choices[f]["best"].copy()
        rows.append(item.pop("params") | item)
    table = pd.DataFrame(rows)
    show_table(table)
    write_csv(ctx.out/"best_params_all_folds.csv",table)
    write_json(ctx.out/"experiment_18.json",dict(source=RUN_ID,channels=ref.CHANNELS,
               settings=ctx.settings,folds=[ctx.choices[f]["best"] | {"split":digest(ctx.plans[f])}
                                           for f in FOLD_IDS]))
    return table


def final_fit(ctx,f,kind,prepared):
    train,val,scale = prepared
    spec = ctx.choices[f][kind]
    cfg = replace(config(ctx,spec["params"]),epochs=spec["epochs"])
    folder = ctx.out/f"fold_{f}"
    if kind=="control":
        folder = folder/"nested_16"
    folder.mkdir(exist_ok=True)
    identity = dict(data=ctx.key,fold=f,kind=kind,protocol={"config":asdict(cfg)},
                    split=digest(ctx.plans[f]),scaler=scale,trial=spec["trial"])
    done = folder/"complete.json"
    if done.exists():
        check(read(done)["key"]==digest(identity),folder)
        print(f"Dış {f} {kind} tamamlanmış, atlandı.")
        return
    write_json(folder/"feature_scaler.json",scale)
    write_json(folder/"config.json",identity)
    device = ctx.device
    engine.seed_everything(cfg.seed+f)
    model = engine.TemporalHead(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    amp = torch.amp.GradScaler("cuda",enabled=False)
    path = folder/"resume_checkpoint.pt"
    if path.exists():
        saved = engine.load_resume(path,identity,cfg,(len(train),len(val)))
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        amp.load_state_dict(saved["amp_scaler"])
        engine.restore_rng(saved["rng"])
        progress = saved["progress"]
        print("Devam",f,kind,progress["epoch"],progress["phase"],progress["train_count"])
        del saved
    else:
        progress = dict(history=[],counter=0,best=-1.)
        engine.new_epoch(progress,1,len(train),cfg,f)
    last = time.monotonic()
    def save():
        nonlocal last
        engine.synchronized(device)
        now = time.monotonic()
        progress["seconds"] += now-last
        last = now
        engine.atomic_checkpoint(path,dict(schema=engine.mp.RESUME_SCHEMA,identity=identity,
                progress=progress,model=model.state_dict(),optimizer=optimizer.state_dict(),
                amp_scaler=amp.state_dict(),rng=engine.rng_state()))
    while progress["phase"]=="train":
        engine.pass_batches(model,train,progress,cfg,device,criterion,save,optimizer,amp)
        epoch = progress["epoch"]
        loss = progress["train_loss"]/len(train)
        progress["history"].append(dict(epoch=epoch,train_loss=loss,seconds=progress["seconds"]))
        print(f"Dış {f} {kind} | Epok {epoch}/{cfg.epochs} eğitim kaybı {loss:.5f}",flush=True)
        if epoch<cfg.epochs:
            engine.new_epoch(progress,epoch+1,len(train),cfg,f)
        else:
            # Dış doğrulama ilk kez sabit epok bütçesi tüketildikten sonra açılır.
            progress["phase"]="validation"
            progress["last_train"]=progress["history"].pop()
            progress["seconds"]=0.
        save()
    engine.pass_batches(model,val,progress,cfg,device,criterion,save)
    progress["history"].append(progress["last_train"])
    frame = pd.DataFrame(progress["predictions"]).assign(fold=f)
    metrics = ref.scores(frame) | dict(epochs=cfg.epochs,val_loss=progress["validation_loss"]/len(val),
                 seconds=sum(r["seconds"] for r in progress["history"]),
                 parameters=sum(p.numel() for p in model.parameters()))
    engine.atomic_checkpoint(folder/"best_model.pt",dict(identity=identity,model=model.state_dict(),
                                                        epoch=cfg.epochs,validation=metrics))
    write_csv(folder/"training_history.csv",progress["history"])
    write_csv(folder/"validation_predictions.csv",frame)
    write_json(folder/"validation_metrics.json",metrics)
    write_json(done,dict(key=digest(identity),epochs=cfg.epochs))
    print(f"Dış {f} {kind} • Makro F1 {metrics['macro_f1']:.4f}")


def finals(ctx):
    for f in FOLD_IDS:
        prepared = scaled(ctx,ctx.plans[f])
        for kind in ("control","best"):
            final_fit(ctx,f,kind,prepared)


def plots(ctx):
    from optuna.importance import FanovaImportanceEvaluator, get_param_importances
    importance = []
    overview,axes = plt.subplots(2,2,figsize=(11,6))
    for f in FOLD_IDS:
        folder = ctx.out/f"fold_{f}"
        state = ctx.studies[f]
        data = pd.DataFrame(state.rows)
        full = data[data.status=="COMPLETE"]
        top = full.nlargest(10,"macro_f1")
        print("Dış fold",f,"• en iyi 10")
        show_table(top[["trial","macro_f1","sd",*SPACE]])
        write_csv(folder/"top10.csv",top)
        def history(ax):
            ax.scatter(full.trial,full.macro_f1,label="Tam")
            ax.plot(full.trial,full.macro_f1.cummax(),color="darkorange",label="En iyi")
            cut = data[data.status=="PRUNED"]
            ax.scatter(cut.trial,cut.macro_f1,marker="x",color="gray",label="Budanan (kısmi)")
            ax.set(title=f"Dış {f}",xlabel="Deneme (0 tabanlı)",ylabel="İç Makro F1")
            ax.legend(fontsize=8)
        history(axes.flat[f])
        try:
            imp = get_param_importances(state.study,evaluator=FanovaImportanceEvaluator(seed=42))
        except (ValueError,RuntimeError) as exc:
            print("Önem hesaplanamadı",exc)
            imp = {}
        for k in SPACE:
            importance.append(dict(fold=f,parameter=k,importance=imp.get(k,np.nan)))
        fig,panels = plt.subplots(3,3,figsize=(15,11))
        history(panels[0,0])
        if imp:
            pd.Series(imp,dtype=float).sort_values().plot.barh(ax=panels[0,1],title="fANOVA")
        else:
            panels[0,1].set_title("Yetersiz değişim")
        for k,ax in zip(SPACE,panels.flat[2:]):
            ax.scatter(full[k],full.macro_f1,c=full.macro_f1,cmap="viridis")
            ax.set(xlabel=k,ylabel="İç Makro F1")
            if k in ("learning_rate","weight_decay"):
                ax.set_xscale("log")
        figure(fig,folder/"optimization_history.png")
        fig,ax = plt.subplots(figsize=(12,4))
        z = full[[*SPACE,"macro_f1"]].copy()
        for k in ("learning_rate","weight_decay"):
            z[k]=np.log10(z[k])
        z = (z-z.min())/(z.max()-z.min()).replace(0,1)
        for _,r in z.sort_values("macro_f1").iterrows():
            ax.plot(range(len(z.columns)),r.values,color=plt.cm.viridis(r.macro_f1),alpha=.75)
        ax.set(xticks=range(len(z.columns)),xticklabels=z.columns,ylabel="Min–maks ölçeği",
               title=f"Dış {f} • Paralel koordinatlar • sarı daha yüksek Makro F1")
        figure(fig,folder/"parallel_coordinates.png")
    figure(overview,ctx.out/"optimization_history.png")
    imp = pd.DataFrame(importance)
    write_csv(ctx.out/"hyperparameter_importance.csv",imp)
    ranked = imp.groupby("parameter").importance.mean().dropna().sort_values(ascending=False)
    ctx.interpretation = ("Dış fold ortalamasında en yüksek fANOVA önemleri " +
        ", ".join(f"{k} ({v:.3f})" for k,v in ranked.head(3).items()) +
        ". Bu sıralama tamamlanan denemelerdeki skor değişkenliğini açıklar. Nedensel etki göstermez."
        if len(ranked) else "Parametre önemini değerlendirmek için yeterli değişim yok.")
    print(ctx.interpretation)


def metrics(df):
    y = df.true_label
    p,r,_ = precision_recall_curve(y,df.drowsiness_probability)
    return ref.metric(df) | dict(F2=fbeta_score(y,df.predicted_label,beta=2,zero_division=0),
                                 PR_AUC=auc(r,p))


def original(ctx,name):
    source = SimpleNamespace(**vars(ctx))
    if name=="16":
        source.cfg = SearchConfig(**ctx.reference_config)
        source.signature = read(ctx.roots["16"]/"config.json")["data"]
    df,t,_ = ref.collect(source,name)
    width = 3 if name=="07" else 4
    cls = SearchConfig if width==4 else engine.LandmarkConfig
    model = engine.TemporalHead(cls(**(asdict(source.cfg) | {"input_size":width})))
    return df,t.assign(parameters=sum(p.numel() for p in model.parameters()))


def evaluated(ctx,kind):
    frames,rows = [],[]
    for f in FOLD_IDS:
        folder = ctx.out/f"fold_{f}"
        if kind=="control":
            folder = folder/"nested_16"
        check((folder/"complete.json").exists(),folder)
        df = pd.read_csv(folder/"validation_predictions.csv",float_precision="round_trip")
        target = pd.DataFrame(ctx.plans[f][1]).assign(fold=f)
        check(df[KEY].to_dict("records")==target[KEY].to_dict("records"),folder)
        m = read(folder/"validation_metrics.json")
        check(df.drowsiness_probability.between(0,1).all() and
              (df.predicted_label==(df.drowsiness_probability>=ctx.settings["threshold"])).all()
              and np.isclose(m["macro_f1"],metrics(df)["macro_f1"]),folder)
        frames.append(df)
        rows.append(dict(fold=f,**metrics(df),seconds=m["seconds"],parameters=m["parameters"],
                         epochs=m["epochs"]))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(rows)


def compare(ctx):
    results = {n:original(ctx,n) for n in ("07","16")}
    results["16-nested"] = evaluated(ctx,"control")
    results["17"] = evaluated(ctx,"best")
    fig,axes = plt.subplots(1,4,figsize=(15,4))
    rows,drivers,folds = [],[],[]
    wide = None
    for ax,(name,(df,t)) in zip(axes,results.items()):
        eye.confusion(ax,df,name)
        by = [dict(model=name,driver_id=k,clips=len(g),positive_rate=g.predicted_label.mean(),
                   **ref.metric(g)) for k,g in df.groupby("driver_id")]
        drivers.extend(by)
        folds.append(t.assign(model=name))
        seconds = sum(r["seconds"] for s in ctx.studies.values() for r in s.rows
                      if name=="17" or (name=="16-nested" and r["trial"]==0))
        rows.append(dict(model=name,fold_mean=t.macro_f1.mean(),fold_sd=t.macro_f1.std(ddof=1),
                         driver_mean=np.mean([r["macro_f1"] for r in by]),**metrics(df),
                         fit_seconds=t.seconds.sum(),search_seconds=seconds,
                         mean_parameters=t.parameters.mean()))
        part = df[KEY].assign(**{f"prediction_{name}":df.predicted_label,
                                 f"probability_{name}":df.drowsiness_probability})
        wide = part if wide is None else wide.merge(part,on=KEY,validate="one_to_one")
    check(len(wide)==len(ctx.features),"OOF kapsamı")
    figure(fig,ctx.out/"confusion_matrix.png")
    wide["predicted_label"]=wide.prediction_17
    wide["drowsiness_probability"]=wide.probability_17
    write_csv(ctx.out/"oof_predictions.csv",wide)
    write_csv(ctx.out/"fold_results.csv",pd.concat(folds,ignore_index=True))
    table = pd.DataFrame(rows)
    write_csv(ctx.out/"model_comparison.csv",table)
    show_table(table)
    indexed = table.set_index("model")
    diff = pd.DataFrame({n:indexed.loc["17"]-indexed.loc[n] for n in ("16","16-nested")})
    diff.columns = ["17 − 16","17 − 16-nested"]
    show_table(diff.reset_index())
    write_csv(ctx.out/"changes.csv",diff.reset_index())
    ctx.table,ctx.drivers = indexed,pd.DataFrame(drivers)


def analyze(ctx):
    drivers = ctx.drivers
    write_csv(ctx.out/"driver_metrics.csv",drivers)
    ctx.focus = drivers[drivers.driver_id.isin(["S06","S10"])].sort_values(["driver_id","model"])
    show_table(ctx.focus)
    fig,axes = plt.subplots(2,2,figsize=(12,max(8,drivers.driver_id.nunique()*.8)))
    for ax,key,title in zip(axes.flat,["macro_f1","accuracy","recall","specificity"],
                            ["Makro F1","Doğruluk","Uykululuk duyarlılığı","Özgüllük"]):
        h = drivers.pivot(index="driver_id",columns="model",values=key).astype(float)
        ax.imshow(h,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        ax.set(xticks=range(4),xticklabels=h.columns,yticks=range(len(h)),yticklabels=h.index,title=title)
        for (i,j),v in np.ndenumerate(h.values):
            ax.text(j,i,f"{v:.3f}" if np.isfinite(v) else "—",ha="center",va="center",
                    color="white" if v>.55 else "black")
    figure(fig,ctx.out/"driver_heatmap.png")
    changes = []
    ctx.counts = []
    for name in ("16","16-nested"):
        d = {}
        for k in ("macro_f1","recall","FN","FP"):
            h = drivers.pivot(index="driver_id",columns="model",values=k).astype(float)
            d[k+"_ref"],d[k+"_17"],d[k+"_delta"] = h[name],h["17"],h["17"]-h[name]
        change = pd.DataFrame(d).reset_index().assign(reference=name)
        changes.append(change)
        diff = change.macro_f1_delta.round(12)
        ctx.counts.append(f"17, {name} ile karşılaştırıldığında Makro F1 {sum(diff>0)} sürücüde yükseldi, "
                          f"{sum(diff<0)} sürücüde düştü, {sum(diff==0)} sürücüde aynı kaldı.")
    table = pd.concat(changes,ignore_index=True)
    show_table(table)
    write_csv(ctx.out/"driver_changes.csv",table)
    paired = drivers[drivers.model.isin(["16-nested","17"])].copy()
    paired["model"]=paired.model.map({"16-nested":"07","17":"16"})
    ctx.interval = ref.bootstrap(paired)
    print(*ctx.counts, "Eşleştirilmiş %95 aralık",ctx.interval,sep="\n")


def report(ctx):
    a,b = ctx.interval
    t = ctx.table
    delta = t.loc["17","macro_f1"]-t.loc["16-nested","macro_f1"]
    lines = ["17 • Sürücü bazlı iç içe çapraz doğrulama",
             "07 ve 16 kayıtlarında dış doğrulama en iyi epoku belirledi. Doğrudan kontrol 16-nested koşusudur.",
             "16-nested ve 17 için epok sayısı iç en iyi epokların medyanıdır. Dış doğrulama bir kez kullanıldı.",
             f"17 birleşik Makro F1 {t.loc['17','macro_f1']:.4f}, fold ortalaması "
             f"{t.loc['17','fold_mean']:.4f} ± {t.loc['17','fold_sd']:.4f}.",
             f"17 − 16-nested birleşik Makro F1 farkı {delta:+.4f}. Sürücü bootstrap %95 aralığı [{a:+.4f}, {b:+.4f}].",
             "Aralık sıfırı içeriyor. Farkın yönü belirsiz." if a<=0<=b else
             "Aralık bu örneklemde "+("17" if a>0 else "16-nested")+" lehine.",
             "Aralık sabit OOF tahminlerine dayanır. Eğitimin yeniden çalıştırılmasındaki değişkenliği kapsamaz.",
             *ctx.counts,ctx.interpretation,t.round(4).to_string(),"S06 ve S10",ctx.focus.round(4).to_string(index=False)]
    for driver,g in ctx.focus.groupby("driver_id"):
        x = g.set_index("model")
        lines.append(f"{driver} • 17 − 16-nested Makro F1 {x.loc['17','macro_f1']-x.loc['16-nested','macro_f1']:+.4f}, "
                     f"FN {x.loc['17','FN']-x.loc['16-nested','FN']:+d}, FP {x.loc['17','FP']-x.loc['16-nested','FP']:+d}.")
    text = "\n".join(lines)
    tmp = ctx.out/"rapor.partial"
    tmp.write_text(text,encoding="utf8")
    tmp.replace(ctx.out/"sonuc_raporu.txt")
    print(text,"\n",ctx.out)

