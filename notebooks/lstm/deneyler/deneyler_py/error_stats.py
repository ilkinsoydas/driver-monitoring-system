"""Klip, sürücü ve özellik bazlı keşifsel analiz."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from IPython.display import display
from error_data import MODELS, csv, digest, file_sha

LABELS = ["Uyanık","Uykulu"]


def heatmap(x,ax=None,annot=False,fmt=".2f",cmap="Blues",cbar=True,
            xticklabels=None,yticklabels=None,**kwargs):
    ax = ax if ax is not None else plt.gca()
    a = np.array(x)
    img = ax.imshow(a,aspect="auto",cmap=cmap,**kwargs)
    ax.set_xticks(range(a.shape[1]),xticklabels if xticklabels is not None else x.columns,
                  rotation=90 if a.shape[1]>5 else 0)
    ax.set_yticks(range(a.shape[0]),yticklabels if yticklabels is not None else x.index)
    if cbar:
        ax.figure.colorbar(img,ax=ax)
    if annot:
        for (i,j),value in np.ndenumerate(a):
            if np.isfinite(value):
                r,g,b,_ = img.cmap(img.norm(value))
                ax.text(j,i,format(value,fmt),ha="center",va="center",
                        color="black" if .3*r+.59*g+.11*b>.52 else "white")


def save(out,name):
    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=145,bbox_inches="tight")
    plt.show()
    plt.close(fig)


def metric(y,p):
    y,p = np.asarray(y,int),np.asarray(p,int)
    tn,fp,fn,tp = np.bincount(2*y+p,minlength=4)
    def ratio(a,b):
        return a/b if b else np.nan
    f1 = ratio(2*tp,2*tp+fp+fn)
    both = tp+fn>0 and tn+fp>0
    return dict(n=len(y),awake=tn+fp,drowsy=tp+fn,accuracy=ratio(tp+tn,len(y)),
                macro_f1=(f1+ratio(2*tn,2*tn+fp+fn))/2 if both else np.nan,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=f1 if tp+fn else np.nan,
                specificity=ratio(tn,tn+fp),TP=tp,TN=tn,FP=fp,FN=fn)


def summary(df,out):
    folds,pooled,drivers = [],[],[]
    fig,axes = plt.subplots(1,4,figsize=(14,3.2))
    for m,ax in zip(MODELS,axes):
        col = "prediction_"+m
        r = metric(df.true_label,df[col])
        pooled.append(dict(model=m,**r))
        heatmap([[r["TN"],r["FP"]],[r["FN"],r["TP"]]],annot=True,fmt="d",
                    cmap="Blues",cbar=False,xticklabels=LABELS,yticklabels=LABELS,ax=ax)
        ax.set(title=f"{m} · Birleşik doğrulama",xlabel="Tahmin",ylabel="Gerçek")
        for f,g in df.groupby("fold"):
            folds.append(dict(model=m,fold=f,**metric(g.true_label,g[col])))
        for driver,g in df.groupby("driver_id"):
            drivers.append(dict(model=m,driver_id=driver,invalid_face=1-g.landmark_valid.mean(),
                                **metric(g.true_label,g[col])))
    save(out,"karisiklik")
    folds,pooled,drivers = map(pd.DataFrame,(folds,pooled,drivers))
    means = folds.drop(columns="fold").groupby("model").mean()
    means["macro_f1_std"] = folds.groupby("model").macro_f1.std(ddof=1)
    for name,t in [("foldlar",folds),("birlesik",pooled),("suruculer",drivers),
                   ("fold_ortalamalari",means.reset_index())]:
        csv(out/(name+".csv"),t)
    print("Fold ortalamaları ve örnek standart sapması")
    display(means.round(4))
    print("Birleşik doğrulama sonuçları")
    display(pooled.round(4))
    mat = drivers.pivot(index="driver_id",columns="model",values="macro_f1")
    acc = drivers.pivot(index="driver_id",columns="model",values="accuracy")
    fig,axes = plt.subplots(1,2,figsize=(10,max(5,len(mat)*.31)))
    for ax,x,label in zip(axes,[mat,acc],["Macro F1","Doğruluk"]):
        ax.set_facecolor("#dedede")
        heatmap(x,annot=True,fmt=".2f",vmin=0,vmax=1,cmap="viridis",ax=ax)
        ax.set(title=label+" · gri alan tanımsız",xlabel="Model",ylabel="Sürücü")
    save(out,"surucu")
    for m,g in drivers.dropna(subset=["macro_f1"]).groupby("model"):
        print(m,"en düşük ve en yüksek sürücü Macro F1")
        display(g.loc[[g.macro_f1.idxmin(),g.macro_f1.idxmax()]].round(3))
    return drivers


def errors(df,out):
    n,y = df.error_count,df.true_label
    e = pd.DataFrame({m:df["prediction_"+m].ne(y).astype(int) for m in MODELS})
    high = pd.DataFrame({m:e[m].astype(bool) & np.where(y==1,df["probability_"+m]<=.1,
                            df["probability_"+m]>=.9) for m in MODELS})
    groups = {"hepsi_dogru":n==0,"hepsi_yanlis":n==4,"uc_yanlis":n==3,
              "anlasmazlik":n.between(1,3),"ortak_FN":(n==4)&(y==1),
              "ortak_FP":(n==4)&(y==0),"yuksek_guven_yanlis":high.any(axis=1)}
    for name,mask in groups.items():
        csv(out/"gruplar"/(name+".csv"),df.join(high.add_prefix("high_error_"))[mask])
    display(pd.Series({k:int(v.sum()) for k,v in groups.items()},name="Klip sayısı"))
    intersection = e.T@e
    csv(out/"kesisim.csv",intersection,True)
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    heatmap(intersection,annot=True,fmt="d",ax=axes[0],cmap="Oranges")
    axes[0].set_title("Aynı klipte hata sayısı")
    counts = n.value_counts().reindex(range(5),fill_value=0)
    axes[1].bar_label(axes[1].bar(counts.index,counts.values))
    axes[1].set(title="Klip başına hata dağılımı",xlabel="Yanılan model sayısı",ylabel="Klip sayısı",xticks=range(5))
    save(out,"hatalar")


def hands(df,out):
    h = df.hand_present
    status = np.select([h==1,h==0],["Var","Yok"],default="Ölçülemedi")
    a,b = df.prediction_07.eq(df.true_label),df.prediction_10.eq(df.true_label)
    pair = np.select([~a&b,a&~b,a&b],["07 yanlış 10 doğru","07 doğru 10 yanlış","İkisi doğru"],default="İkisi yanlış")
    t = df.assign(hareket=status,durum=pair)
    csv(out/"el_agiz_klipler.csv",t)
    counts = pd.crosstab(t.true_label,t.hareket).reindex(columns=["Var","Yok","Ölçülemedi"],fill_value=0)
    counts["tümünde_oran"] = counts.Var/counts.sum(axis=1)
    counts["ölçülenlerde_oran"] = counts.Var/(counts.Var+counts.Yok)
    counts.index = LABELS
    pair_table = pd.crosstab([t.hareket,t.true_label],t.durum)
    results = pd.DataFrame([dict(hareket=k,model=m,**metric(g.true_label,g["prediction_"+m]))
                            for k,g in t.groupby("hareket") for m in ("07","10")])
    for name,x in [("hareket",counts),("gecis",pair_table),("hareket_metrikleri",results)]:
        csv(out/(name+".csv"),x,True)
        display(x.round(4))
    print("Kısmen ölçülemeyen klipler",int(df.hand_valid.between(0,1,inclusive="neither").sum()))
    return t


def bootstrap_auc(x,y,driver,weights):
    # Her sürücü çifti için uykulu > uyanık karşılaştırmalarını bir kez hesapla.
    pos,neg = y==1,y==0
    if not pos.any() or not neg.any():
        return [np.nan]*4+[0]
    k = weights.shape[1]
    wins = np.zeros((k,k))
    for j in np.unique(driver[neg]):
        a = np.sort(x[neg & (driver==j)])
        rank = (np.searchsorted(a,x[pos],"left")+np.searchsorted(a,x[pos],"right"))/2
        wins[:,j] = np.bincount(driver[pos],weights=rank,minlength=k)
    denom = (weights@np.bincount(driver[pos],minlength=k))*(weights@np.bincount(driver[neg],minlength=k))
    num = ((weights@wins)*weights).sum(axis=1)
    samples = num[denom>0]/denom[denom>0]
    auc = wins.sum()/(pos.sum()*neg.sum())
    ci = np.quantile(samples,[.025,.975]) if len(samples) else [np.nan,np.nan]
    return [auc,2*auc-1,*ci,len(samples)]


def features(df,cols,out,repeats=1000):
    d,drivers = pd.factorize(df.driver_id)
    k = len(drivers)
    w = np.random.default_rng(42).multinomial(k,np.ones(k)/k,size=repeats)
    key = digest([file_sha(out/"oof.csv"),file_sha(__file__),repeats])
    path = out/"cache"/("auc_"+key+".csv")
    if path.exists():
        table = pd.read_csv(path)
    else:
        rows = []
        for col in cols:
            keep = df[col].notna().to_numpy()
            x,y = df[col].to_numpy()[keep],df.true_label.to_numpy()[keep]
            auc,delta,lo,hi,n = bootstrap_auc(x,y,d[keep],w)
            row = dict(feature=col,auc=auc,cliff_delta=delta,auc_low=lo,auc_high=hi,
                       usable_bootstrap=n,missing=int((~keep).sum()),separation=abs(auc-.5))
            for i,label in enumerate(["awake","drowsy"]):
                vals = pd.Series(x[y==i])
                row.update({label+"_n":len(vals),label+"_mean":vals.mean(),label+"_median":vals.median(),
                            label+"_std":vals.std()})
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("separation",ascending=False)
        csv(path,table)
    table["delta_low"] = 2*table.auc_low-1
    table["delta_high"] = 2*table.auc_high-1
    csv(out/"ozellikler.csv",table)
    display(table.round(4))
    corr = df[cols].corr(method="spearman")
    csv(out/"korelasyon.csv",corr,True)
    plt.figure(figsize=(13,11))
    heatmap(corr,cmap="coolwarm",vmin=-1,vmax=1)
    plt.title("Klip özellikleri · Spearman korelasyonu")
    save(out,"korelasyon")
    for start in range(0,len(cols),5):
        block = cols[start:start+5]
        fig,axes = plt.subplots(len(block),3,figsize=(13,2.55*len(block)),squeeze=False)
        for row,col in zip(axes,block):
            values = [df.loc[df.true_label==i,col].dropna().to_numpy() for i in (0,1)]
            if not sum(map(len,values)):
                row[0].set_title(col+" · Ölçüm yok")
                continue
            bins = np.histogram_bin_edges(np.concatenate(values),bins=25)
            for i,x in enumerate(values):
                if len(x):
                    row[0].hist(x,bins=bins,alpha=.5,label=LABELS[i],weights=np.ones(len(x))/len(x))
                    row[1].boxplot(x,positions=[i],widths=.4)
                    if len(x)>1 and np.ptp(x)>0:
                        row[2].violinplot(x,positions=[i],showmedians=True)
                    else:
                        row[2].scatter(i,x[0])
            row[0].legend(fontsize=8)
            for ax,title in zip(row,["Sınıf içi oran","Kutu grafiği","Keman grafiği"]):
                ax.set_title(col+" · "+title,fontsize=10)
            for ax in row[1:]:
                ax.set_xticks([0,1],LABELS)
        save(out,f"dagilim_{start:02}")
    return table


def thresholds(df,out):
    print("Keşifsel eşik taraması aynı doğrulama verisini kullanır. Seçilen eşikler tarafsız performans tahmini değildir.")
    rows,targets,common = [],[],{}
    fig,axes = plt.subplots(1,2,figsize=(11,4))
    y = df.true_label
    for m in MODELS:
        p = df["probability_"+m]
        for step in range(10,91):
            rows.append(dict(model=m,threshold=step/100,**metric(y,p>=step/100)))
        fp,tp,cut = roc_curve(y,p,drop_intermediate=False)
        precision,recall,_ = precision_recall_curve(y,p)
        counts = pd.Series(np.rint(fp*(y==0).sum()).astype(int),index=np.rint(tp*y.sum()).astype(int))
        common[m] = counts.groupby(level=0).min()
        axes[0].plot(fp,tp,label=f"{m} · {roc_auc_score(y,p):.3f}")
        axes[1].plot(recall,precision,label=m)
        for target in (.7,.8,.85,.9,.95):
            i = np.flatnonzero(tp>=target)[0]
            targets.append(dict(model=m,target=target,recall=tp[i],FP=round(fp[i]*(y==0).sum()),threshold=cut[i]))
    axes[0].plot([0,1],[0,1],"k--")
    axes[0].set(title="ROC eğrileri ve eğri altı alan",xlabel="Yanlış alarm oranı",ylabel="Duyarlılık")
    axes[1].set(title="Kesinlik ve duyarlılık",xlabel="Duyarlılık",ylabel="Kesinlik")
    for ax in axes:
        ax.legend()
    save(out,"roc_pr")
    sweep,targets = pd.DataFrame(rows),pd.DataFrame(targets)
    exact = pd.concat(common,axis=1,join="inner").sort_index()
    exact.index = exact.index/y.sum()
    exact.index.name = "recall"
    csv(out/"tam_esit_duyarlilik.csv",exact,True)
    print("Tam eşit duyarlılıkta yanlış alarm sayıları · hedeflere en yakın ortak noktalar")
    display(exact.iloc[np.unique([np.argmin(abs(exact.index-q)) for q in (.7,.8,.85,.9,.95)])])
    csv(out/"esikler.csv",sweep)
    csv(out/"esit_duyarlilik.csv",targets)
    print("Ortak asgari duyarlılıkta en az yanlış alarm · eşit skorlar nedeniyle gerçekleşen oranlar farklı olabilir")
    display(targets.pivot(index="target",columns="model",values=["FP","recall"]).round(4))
    fig,axes = plt.subplots(2,3,figsize=(14,7))
    for ax,col,label in zip(axes.flat,["macro_f1","precision","recall","specificity","FN","FP"],
                            ["Macro F1","Kesinlik","Duyarlılık","Özgüllük","Kaçırılan","Yanlış alarm"]):
        for m,g in sweep.groupby("model"):
            ax.plot(g.threshold,g[col],label=m)
        ax.set(title=label,xlabel="Karar eşiği")
    axes[0,0].legend()
    save(out,"esik_tarama")
    return targets

