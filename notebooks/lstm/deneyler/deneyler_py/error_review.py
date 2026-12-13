"""Kör manuel inceleme ve ölçümlere dayalı Türkçe rapor."""
from datetime import datetime,timezone
from pathlib import Path
from zipfile import ZipFile
import hashlib
import subprocess
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Video, Markdown, clear_output
from error_data import MODELS,csv,require

OPTIONS = ["Belirgin uykululuk belirtisi var","Belirgin uyanıklık belirtisi var",
           "Belirsiz","Görüntü kalitesi yetersiz","Olası etiket uyuşmazlığı"]


def video_file(archives,v,out):
    from shutil import which
    candidates = [archives/n for n in ("sust_ddd_raw.zip","sust-ddd.zip")]
    for path in candidates:
        if not path.is_file():
            continue
        with ZipFile(path) as z:
            found = []
            for m in z.infolist():
                parts = m.filename.replace("\\","/").split("/")
                if ("__MACOSX" not in parts and ".." not in parts and
                        "/".join(parts[-2:])==v and not m.is_dir()):
                    found.append(m)
            if not found:
                continue
            require(len(found)==1,"Arşivde aynı klip birden çok kez geçiyor.")
            m = found[0]
            key = hashlib.sha256(f"{v}/{m.CRC}/{m.file_size}".encode()).hexdigest()
            dest = out/"video_cache"/(key+".mp4")
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp)/"clip.mp4"
                    src.write_bytes(z.read(m))
                    part = dest.with_suffix(".partial.mp4")
                    exe = which("ffmpeg")
                    if not exe:
                        import imageio_ffmpeg
                        exe = getattr(imageio_ffmpeg,"get_ffmpeg_exe",lambda:None)()
                    if not exe:
                        print("FFmpeg yok. Özgün MP4 kullanılıyor, oynatma tarayıcının codec desteğine bağlı.")
                        part.write_bytes(src.read_bytes())
                        part.replace(dest)
                        return dest
                    subprocess.run([exe,"-y","-loglevel","error",
                        "-i",str(src),"-an","-vcodec","libx264","-pix_fmt","yuv420p",
                        "-movflags","+faststart",str(part)],check=True)
                    part.replace(dest)
            return dest
    raise FileNotFoundError("Seçili klip bulunamadı. Aranan arşivler "+str(candidates))


def reviews(out):
    path = out/"manuel.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["video_id","karar","notlar","kor","utc"])


def record(out,v,choice,note,blind):
    require(choice in OPTIONS,"Değerlendirme seçin.")
    rows = reviews(out)
    rows.loc[len(rows)] = [v,choice,note,blind,datetime.now(timezone.utc).isoformat()]
    csv(out/"manuel.csv",rows)


def select(df,driver,label,count,kind,hand):
    mask = pd.Series(True,index=df.index)
    if driver is not None:
        mask &= df.driver_id==driver
    if label is not None:
        mask &= df.true_label==label
    if count is not None:
        mask &= df.error_count==count
    if kind=="Hatalı":
        mask &= df.error_count>0
    elif kind=="Tümü yanlış":
        mask &= df.error_count==4
    elif kind in ("FN","FP"):
        mask &= (df.error_count>0)&(df.true_label==int(kind=="FN"))
    elif kind=="Rastgele doğru":
        mask &= df.error_count==0
    if hand is not None:
        mask &= df.hand_present.fillna(-1)==hand
    return df[mask].sample(frac=1).reset_index(drop=True)


def interface(df,data,archives,out,refresh):
    import ipywidgets as w
    def drop(title,values):
        return w.Dropdown(description=title,options=[("Tümü",None)]+values,layout=w.Layout(width="240px"))
    driver = drop("Sürücü",[(d,d) for d in sorted(df.driver_id.unique())])
    label = drop("Gerçek", [("Uyanık",0),("Uykulu",1)])
    count = drop("Hata",[(str(i),i) for i in range(5)])
    kind = drop("Grup",[(s,s) for s in ("Hatalı","Tümü yanlış","FN","FP","Rastgele doğru")])
    hand = drop("El-ağız",[("Var",1),("Yok",0),("Ölçülemedi",-1)])
    blind = w.Checkbox(value=True,description="Etiketi ve tahminleri gizle")
    choice = w.Dropdown(options=[("Karar seçin",None)]+[(s,s) for s in OPTIONS],layout=w.Layout(width="340px"))
    note = w.Text(placeholder="İsteğe bağlı not")
    player,chart = [w.Output(layout=w.Layout(width="49%")) for _ in range(2)]
    info,msg = w.Output(),w.Output()
    state = {}
    def reveal(*_):
        with info:
            clear_output(wait=False)
            if "row" in state and not blind.value:
                state["seen"] = True
                r = state["row"]
                print(r.video_id,r.driver_id,"Gerçek sınıf",int(r.true_label))
                print("Model · tahmin · uykulu olasılığı")
                for m in MODELS:
                    print(m,int(r["prediction_"+m]),round(r["probability_"+m],4))
    def move(step):
        filters = tuple(x.value for x in (driver,label,count,kind,hand))
        if not step or state.get("filters")!=filters:
            state.update(filters=filters,subset=select(df,*filters),i=0)
        g = state["subset"]
        state.pop("row",None)
        for box in (player,chart,info,msg):
            box.clear_output()
        choice.value,note.value = None,""
        if g.empty:
            with msg:
                print("Filtrelerle eşleşen klip yok.")
            return
        state["i"] = (state["i"]+step)%len(g)
        r = g.iloc[state["i"]]
        with msg:
            print(f"Klip {state['i']+1}/{len(g)}")
        path = video_file(archives,r.video_id,out)
        state.update(row=r,seen=not blind.value)
        with player:
            display(Video(filename=str(path),embed=True,html_attributes='controls style="width:100%"'))
        with chart:
            x,ok,t,_,_ = data[r.video_id]
            fig,ax = plt.subplots(2,1,sharex=True,figsize=(5,3))
            for i,name in enumerate(("EAR","MAR")):
                ax[i].plot(t,np.where(ok,x[:,i],np.nan))
                ax[i].set_ylabel(name)
            ax[1].set_xlabel("Zaman (sn)")
            fig.tight_layout()
            plt.show()
            plt.close(fig)
        reveal()
    def save():
        require("row" in state,"Önce bir klip açın.")
        record(out,state["row"].video_id,choice.value,note.value,not state["seen"])
        refresh()
        with msg:
            print("Değerlendirme kaydedildi. Yeni kayıtlar önceki notları korur.")
    def button(title,action):
        b = w.Button(description=title)
        def clicked(_):
            try:
                action()
            except Exception as exc:
                with msg:
                    print("İşlem tamamlanamadı.",exc)
        b.on_click(clicked)
        return b
    blind.observe(reveal,names="value")
    display(w.VBox([w.HBox([driver,label,count]),w.HBox([kind,hand,blind]),
        w.HBox([button("Seç ve aç",lambda:move(0)),button("Önceki",lambda:move(-1)),
                button("Sonraki",lambda:move(1))]),msg,w.HBox([player,chart]),info,
        w.HBox([choice,note,button("Kaydet",save)])]))


def report(t,drivers,features,targets,out):
    n = len(t)
    total = t.error_count.sum()
    shared = int((t.error_count==4).sum())
    any_err = int((t.error_count>0).sum())
    d = t.groupby("driver_id").error_count.agg(["size","sum","mean"])
    d["rate"] = d["mean"]/4
    top = d.nlargest(max(1,int(np.ceil(.2*len(d)))),"sum")
    worst = d.rate.idxmax()
    strong = features.dropna(subset=["auc"]).head(5)
    lines = ["# 07–10 · Geliştirme kümesi hata analizi",
        f"{n} farklı doğrulama klibinin {any_err} tanesinde en az bir model yanıldı. "
        f"Dört model {shared} klipte birlikte yanıldı. Bunların {int(((t.error_count==4)&(t.true_label==1)).sum())} tanesi ortak kaçırma.",
        "## Sürücü etkisi",
        f"En fazla hataya sahip {len(top)} sürücü kliplerin %{100*top['size'].sum()/n:.1f} kadarını oluşturdu. "
        + (f"Tüm model hatalarındaki payları %{100*top['sum'].sum()/total:.1f}." if total else "Hata yok.")+
        f" En yüksek model başına hata oranı {worst} için %{100*d.loc[worst,'rate']:.1f} ({d.loc[worst,'size']} klip).",
        "## Tek değişkenli ayrım",
        "AUC yüksek skorun uykululuğa karşılık geldiği yönde hesaplandı. 0,5 altı ters ilişkiyi gösterir. "
        "Sıralama 0,5’e uzaklığa göredir. Aralıklar sürücü bazlı bootstrap ile hesaplandı."]
    for r in strong.itertuples():
        lines.append(f"- {r.feature} için AUC {r.auc:.3f} (%95 aralık {r.auc_low:.3f}–{r.auc_high:.3f}), Cliff deltası {r.cliff_delta:.3f}.")
    lines.append("## El-ağız kanalı")
    for name,g in t.groupby("hareket"):
        plus = g[g.durum=="07 yanlış 10 doğru"]
        minus = g[g.durum=="07 doğru 10 yanlış"]
        lines.append(f"- {name} grubunda {len(g)} klipten {len(plus)} tanesinde 10 hatayı düzeltti, {len(minus)} tanesinde yeni hata yaptı. "
                     + "Düzelen örnekler " + (", ".join(plus.video_id.head(4)) or "yok")+".")
    lines.append("Tüm geçişler el_agiz_klipler.csv dosyasındadır. Farklar tek başına nedensel katkı kanıtı değildir.")
    manual = reviews(out).drop_duplicates("video_id",keep="last")
    suspects = manual[manual.karar.isin([OPTIONS[2],OPTIONS[4]])]
    csv(out/"manuel_belirsiz.csv",suspects)
    lines.extend(["## Etiket ve görüntü incelemesi",
        f"{len(manual)} farklı klip incelendi. {len(suspects)} klip belirsiz veya olası uyumsuz olarak işaretlendi. "
        f"{int((manual.karar==OPTIONS[3]).sum())} klipte görüntü kalitesi yetersiz bulundu. Model hatası etiket hatası değildir."])
    lines.extend(f"- {r.video_id} · {r.karar}" for r in suspects.itertuples())
    rate = t.groupby(t.error_count>0).landmark_valid.mean()
    lines.extend(["## Sonraki deney",
        f"- {worst} sürücüsünde sınıf dengesini ve yüz ölçümlerini ayrı inceleyin. "
        f"En az bir hata olan kliplerde ortalama geçerli yüz oranı {rate.get(True,np.nan):.1%}, tümü doğru grupta {rate.get(False,np.nan):.1%}.",
        "- "+("En belirgin ayrımı gösteren "+strong.iloc[0].feature+" özelliğini sürücü bazlı iç doğrulamada tek başına sınayın."
               if len(strong) else "Yeterli geçerli ölçüm olmadığından önce cache kapsamını inceleyin.")])
    g = targets[targets.target==.9]
    lines.append(f"- En az %90 duyarlılıkta en düşük yanlış alarm sayısı {g.FP.min()} (model {', '.join(g.loc[g.FP==g.FP.min(),'model'])}). "
                 "Eşik taraması keşifseldir. Eşiği ayrı iç fold’larda seçip dış doğrulamada değerlendirin.")
    text = "\n\n".join(lines)
    path = out/"rapor.md"
    tmp = path.with_suffix(".partial")
    tmp.write_text(text,encoding="utf8")
    tmp.replace(path)
    return Markdown(text)

