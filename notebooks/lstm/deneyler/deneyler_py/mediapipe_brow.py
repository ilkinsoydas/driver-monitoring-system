"""SUST-DDD processed faces and time-aligned brow blendshapes for experiment 11."""
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve
from zipfile import ZipFile
import hashlib
import shutil
import time

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import efficientnet_mediapipe as engine
import mediapipe_only as previous
import mediapipe_durations as timing
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

RUN_ID = "mediapipe_brow_raise_stacked_lstm_h64_allfolds_v1"
NAMES = ("browInnerUp", "browOuterUpLeft", "browOuterUpRight")
MODEL = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SCHEMA = digest([1, MODEL, NAMES, "processed RGB 224 VIDEO one face per clip"])
EXPECTED = 1639


class Features(dict):
    def __init__(self):
        super().__init__()
        self.brow = {}


@dataclass(frozen=True, kw_only=True)
class BrowConfig(engine.LandmarkConfig):
    input_size: int = 4
    expected_width = 4

    def extend_sequences(self, train, validation, features):
        for subset in (train, validation):
            for v, base in subset.landmarks.items():
                channel = torch.from_numpy(np.nan_to_num(features.brow[v], nan=0.0))
                subset.landmarks[v] = torch.cat((base, channel[:, None]), dim=1)
        return {"brow_code": file_sha(__file__), "schema": SCHEMA}


def settings(reference, timing_path=timing.TIMING):
    ref = asdict(timing.settings(reference, timing_path=timing_path))
    return BrowConfig(**{k: val for k,val in ref.items()
                         if k not in ("ear_threshold","mar_threshold","interval_seconds","input_size")})


def processed_paths(folder, archive, local, missing, records):
    if not missing:
        return {}
    if folder.is_dir():
        paths = {v: folder/v for v in missing}
    else:
        if not archive.is_file():
            raise FileNotFoundError(f"{folder} veya {archive}")
        paths = {}
        with ZipFile(archive) as z:
            members = {}
            for m in z.infolist():
                parts = m.filename.replace("\\","/").split("/")
                v = "/".join(parts[-2:])
                if v not in missing or "__MACOSX" in parts or ".." in parts or m.is_dir():
                    continue
                if v in members:
                    raise ValueError(f"Çift işlenmiş klip: {v}")
                members[v] = m
            for v,m in tqdm(members.items(),desc="processed.zip → Colab"):
                path = local/v
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.is_file() or file_sha(path) != records[v]["source_sha"]:
                    tmp = path.with_suffix(".partial")
                    with z.open(m) as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src,out)
                    tmp.replace(path)
                paths[v] = path
    absent = [v for v in missing if v not in paths or not paths[v].is_file()]
    if absent:
        raise FileNotFoundError("Eksik işlenmiş klipler\n"+"\n".join(absent))
    return paths


def model_path(cache_root, root):
    for path in (cache_root/"face_landmarker.task",root/"face_landmarker.task"):
        if path.is_file() and file_sha(path) == MODEL:
            return path
    tmp = root/"face_landmarker.partial"
    urlretrieve(URL,tmp)
    if file_sha(tmp) != MODEL:
        raise ValueError("Face Landmarker SHA uyuşmuyor.")
    path = root/"face_landmarker.task"
    tmp.replace(path)
    return path


def extract(path, times, model):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True)
    scores = np.full((100,3),np.nan,dtype=np.float32)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS)*times[1],1):
            raise ValueError(f"Video zaman aralığı farklı: {path}")
        with vision.FaceLandmarker.create_from_options(opts) as face:
            for i,t in enumerate(times):
                ok,bgr = cap.read()
                if not ok or bgr.shape != (224,224,3):
                    raise ValueError(f"İşlenmiş kare hatası: {path} [{i}]")
                image = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                result = face.detect_for_video(image,round(t*1000))
                if result.face_blendshapes:
                    by_name = {c.category_name:c.score for c in result.face_blendshapes[0]}
                    values = np.array([by_name[k] for k in NAMES])
                    if np.isfinite(values).all():
                        scores[i] = values
            if cap.read()[0]:
                raise ValueError(f"Fazla kare: {path}")
    finally:
        cap.release()
    return scores


def validate(scores):
    if scores.shape != (100,3) or np.isinf(scores).any() or np.any((scores<0)|(scores>1)):
        raise ValueError("Geçersiz kaş skorları")
    return np.isfinite(scores).all(axis=1)


def read_scores(z, v, meta, times):
    if (z["video_id"].item()!=v or z["schema"].item()!=SCHEMA
            or z["source_sha"].item()!=meta["source_sha"]
            or not np.array_equal(z["frame"],np.arange(100))
            or not np.array_equal(z["time_s"],times)):
        raise ValueError("Kaş cache kimliği veya zaman sırası uyuşmuyor")
    scores = np.column_stack([z[k] for k in NAMES])
    if not np.array_equal(z["brow_ok"],validate(scores)):
        raise ValueError("Kaş geçerlilik maskesi uyuşmuyor")
    return scores


def save(path,v,meta,times,scores,origin):
    valid = validate(scores)
    with NamedTemporaryFile(dir=path.parent,suffix=".partial",delete=False) as f:
        np.savez_compressed(f,video_id=v,schema=SCHEMA,source_sha=meta["source_sha"],
            frame=np.arange(100),time_s=times,brow_ok=valid,origin=origin,
            **dict(zip(NAMES,scores.T)))
    Path(f.name).replace(path)


def prepare(metadata,cache_root,version,reference,folder,archive,local,root,
            timing_path=timing.TIMING):
    start = time.perf_counter()
    config = settings(reference,timing_path)
    audit = engine.SplitAudit(metadata)
    records = previous.read_json(timing_path)
    ids = sorted(audit.eligible)
    if (len(ids)!=EXPECTED or set(records)!=set(ids) or tuple(FOLD_IDS)!=(0,1,2,3)
            or any(audit.rows[v]["split"]!="train_val" for v in ids)):
        raise ValueError(f"07 kapsamında {EXPECTED} klip gerekli. Bulunan {len(ids)}.")
    for fold in FOLD_IDS:
        previous.fold_result(reference,fold,audit)
    cache = FeatureCache.open(cache_root,version)
    root = root/SCHEMA
    root.mkdir(parents=True,exist_ok=True)
    features = Features()
    times, pending, scores, errors = {}, {}, {}, []
    for v in tqdm(ids,desc="07 ve kaş cache denetimi"):
        try:
            meta = records[v]
            path = cache.path(v)
            dest = root/path.name
            with np.load(path,allow_pickle=False) as z:
                times[v] = z["time_s"]
                timing.check_timing(v,meta,times[v],z["frame"],z["source_sha"].item(),
                                    cache.spec["recipe"]["fps"])
                if dest.exists():
                    with np.load(dest,allow_pickle=False) as saved:
                        scores[v] = read_scores(saved,v,meta,times[v])
                elif set(NAMES).issubset(z.files):
                    scores[v] = np.column_stack([z[k] for k in NAMES]).astype(np.float32)
                    validate(scores[v])
                else:
                    pending[v] = dest
            raw,valid,secs = cache.read(v,meta["source_sha"])
            features[v] = ((raw,valid),file_sha(path),secs)
        except Exception as exc:
            errors.append(f"{v}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    fingerprint = digest([audit.signature,version,previous.REFERENCE_ID,
                          [(v,features[v][1]) for v in ids]])
    for fold in FOLD_IDS:
        if previous.read_json(reference/f"fold_{fold}"/"config.json")["data"]!=fingerprint:
            raise ValueError(f"07 klip veya cache özeti farklı: fold {fold}")
        print("Fold",fold,"eğitim/doğrulama",*map(len,audit.plans[fold]))
    for v in scores:
        dest = root/cache.path(v).name
        if not dest.exists():
            save(dest,v,records[v],times[v],scores[v],"07")
    print("Hazır",len(scores),"· çıkarılacak",len(pending))
    paths = processed_paths(folder,archive,local,pending,records)
    if pending:
        model = model_path(cache_root,root)
        import mediapipe
        for v,dest in tqdm(pending.items(),desc="Kaş blendshape",unit="klip"):
            try:
                if file_sha(paths[v]) != records[v]["source_sha"]:
                    raise ValueError("İşlenmiş klip SHA farklı")
                values = extract(paths[v],times[v],model)
                save(dest,v,records[v],times[v],values,mediapipe.__version__)
                scores[v] = values
            except Exception as exc:
                errors.append(f"{v}: {exc}")
                tqdm.write(errors[-1])
    if errors or set(scores)!=set(ids):
        raise RuntimeError("Kaş kapsamı eksik\n"+"\n".join(errors))
    hashes = []
    for v in ids:
        values = scores[v].astype(np.float32)
        features.brow[v] = values.mean(axis=1)
        hashes.append((v,hashlib.sha256(values.tobytes()).hexdigest()))
    audit.signature = digest([fingerprint,SCHEMA,hashes])
    valid = np.isfinite(np.stack(list(features.brow.values())))
    print(f"Geçerli kaş ölçümü {valid.sum()}/{valid.size} ({valid.mean():.2%}) · [B, 100, 4]")
    if not valid.any():
        raise ValueError("Hiç geçerli kaş ölçümü yok.")
    return (audit,None,features,time.perf_counter()-start),config

def distribution(prepared):
    import matplotlib.pyplot as plt
    audit,_,features,_ = prepared
    rows = []
    for fold in FOLD_IDS:
        for row in audit.plans[fold][1]:
            v = row["video_id"]
            x = features.brow[v]
            good = np.isfinite(x)
            rows.append({"video_id":v,"class":"Uykulu" if row["true_label"] else "Uyanık",
                         "valid_ratio":good.mean(),"score":x[good].mean() if good.any() else np.nan})
    frame = pd.DataFrame(rows)
    if frame.video_id.duplicated().any() or set(frame.video_id)!=audit.eligible:
        raise ValueError("Doğrulama kapsamı farklı.")
    fig,ax = plt.subplots(figsize=(8,3.5))
    for name,group in frame.groupby("class"):
        x = group.score.dropna()
        if len(x):
            ax.hist(x,bins=np.linspace(0,1,41),weights=np.full(len(x),100/len(x)),
                    alpha=.55,label=name)
    ax.set(xlabel="Geçerli karelerde ortalama kaş skoru",ylabel="Sınıf içindeki klipler (%)")
    ax.legend()
    plt.show()
    return frame.groupby("class").agg(clips=("score","size"),valid_clips=("score","count"),
        valid_ratio=("valid_ratio","mean"),mean=("score","mean"),median=("score","median"),
        std=("score","std"))


def compare(prepared,config,run,reference):
    audit = prepared[0]
    if run.name != RUN_ID or engine.read_plan(run,config)["data"] != audit.signature:
        raise ValueError("Koşu ve hazırlanan veri farklı.")
    path = run/"fold_results.csv"
    original = pd.read_csv(path)
    if original.fold.tolist() != list(FOLD_IDS):
        raise ValueError(f"Eksik veya çift fold: {path}")
    rows, matrices = [], []
    for fold in FOLD_IDS:
        old,_ = previous.fold_result(reference,fold,audit)
        new,cm = previous.fold_result(run,fold,audit)
        matrices.append(cm)
        new["mean_epoch_seconds"] = original.loc[fold,"mean_epoch_seconds"]
        for key in ("macro_f1","drowsiness_recall","false_negative_count","false_positive_count"):
            new["ref_"+key] = old[key]
            new["delta_"+key] = new[key]-old[key]
        rows.append(new)
    cm = np.sum(matrices,axis=0)
    if cm.sum()!=len(audit.eligible):
        raise ValueError("Birleşik doğrulama kapsamı farklı.")
    table = pd.DataFrame(rows)
    for k in original:
        if k not in table or not np.allclose(original[k],table[k]):
            raise ValueError(f"CSV ve kayıtlı tahminler farklı: {k}")
    if set(original)!=set(table):
        write_csv(path,rows)
    print(path)
    labels = ["Uyanık","Uykulu"]
    return table,pd.DataFrame(cm,index=pd.Index(labels,name="Gerçek"),
                              columns=pd.Index(labels,name="Tahmin"))

