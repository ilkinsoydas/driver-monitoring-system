"""Full raw SUST-DDD coverage, with a strict 07 development boundary."""
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
import hashlib
import shutil
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import hand_mouth_batch as batch
import hand_pilot as pilot
from baseline_data import digest
from mediapipe_hybrid import TIMES, FeatureCache, file_sha

TOTAL = 2074
CLASSES = ("drowsiness", "not drowsiness")


def resolve_raw(folder, archive, local, ids, log):
    ids = set(ids)
    if len(ids) != TOTAL or any(len(v.split("/")) != 2 or v.split("/")[0] not in CLASSES
                                or not v.endswith(".mp4") or "\\" in v for v in ids):
        raise ValueError(f"Beklenen {TOTAL} ham klip. Metadata kapsamı: {len(ids)}")
    if folder is None:
        with ZipFile(archive) as z:
            members = {}
            for m in z.infolist():
                parts = m.filename.replace("\\", "/").split("/")
                if "__MACOSX" in parts or ".." in parts or m.is_dir():
                    continue
                v = "/".join(parts[-2:])
                if v in ids:
                    if v in members:
                        raise ValueError(f"Çift ham klip: {v}")
                    members[v] = m
            stamp = digest(sorted((v,m.CRC,m.file_size) for v,m in members.items()))
            folder = local / stamp
            for v,m in tqdm(members.items(), desc="Ham ZIP → Colab", unit="klip"):
                path = folder/v
                if path.is_file() and path.stat().st_size == m.file_size:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".partial")
                with z.open(m) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024*1024)
                tmp.replace(path)
    actual = {p.relative_to(folder).as_posix() for c in CLASSES for p in (folder/c).glob("*.mp4")
              if not p.name.startswith("._") and p.is_file()}
    issues = [(v, "missing_raw" if v in ids else "unexpected", str(folder/v))
              for v in sorted(actual ^ ids)]
    batch.report_csv(log/"raw_errors.csv", issues)
    if issues:
        raise ValueError(f"Ham kapsam farklı: {issues[:3]} · {log/'raw_errors.csv'}")
    print(f"{len(ids)} ham klip doğrulandı", folder)
    return folder


def extra_mar(g, root, key):
    # Only MAR is needed outside 07. Use the same four pixel-space lip points.
    path = root/"supplemental_mar"/(key+".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            mar = z["mar"]
            if (z["video_id"].item() != g["video_id"].item() or mar.shape != TIMES.shape
                    or not np.array_equal(z["time_s"], TIMES) or np.isinf(mar).any()):
                raise ValueError(f"Ek MAR uyumsuz: {path}")
    else:
        a,b,c,d = g["face"][:,6:10].transpose(1,0,2)
        width = np.linalg.norm(a-b, axis=1)
        mar = np.divide(np.linalg.norm(c-d, axis=1), width,
                        out=np.full_like(width,np.nan), where=width>1e-8)
        buf = BytesIO()
        np.savez_compressed(buf, video_id=g["video_id"], raw_sha=g["raw_sha"], time_s=TIMES, mar=mar)
        batch.atomic_write(path, buf.getvalue())
    return np.column_stack((np.full_like(mar,np.nan), mar)), np.isfinite(mar)


def extras(ids, cache, raw_root, root, rules):
    """Cache-only clips. Never return features to the trainer."""
    log = root/"full"
    recipe = digest([asdict(rules),file_sha(pilot.__file__),file_sha(batch.__file__),file_sha(__file__)])
    status, errors = [], []
    try:
        for v in tqdm(sorted(ids), desc="07 dışı el-ağız", unit="klip"):
            try:
                dest = pilot.geometry_path(root,v)
                if dest.exists():
                    g = pilot.load_geometry(root,v)
                    batch.check_geometry(g,v,TIMES,raw_root/v)
                    action = "reused"
                else:
                    g = pilot.extract_one(v,raw_root,root,TIMES,root/"models")
                    batch.check_geometry(g,v,TIMES)
                    action = "created"
                geom = hashlib.sha256(g["face"].tobytes()+g["hands"].tobytes()).hexdigest()
                key = digest([v,geom,g["raw_sha"].item(), "lip_ratio_v1"])
                if cache.path(v).is_file():
                    with np.load(cache.path(v),allow_pickle=False) as z:
                        raw,valid,_ = cache.read(v,z["source_sha"].item())
                    source = file_sha(cache.path(v))
                else:
                    raw,valid = extra_mar(g,root,key)
                    source = key
                batch.mouth_channel(g,raw,valid,rules,root/"extra_channels"/recipe/dest.name,
                                    digest([key,source,recipe]))
                status.append((v,action,source))
            except Exception as exc:
                errors.append((v,"error",str(exc)))
                tqdm.write(f"{v}: {exc}")
            if (len(status)+len(errors)) % 25 == 0:
                batch.report_csv(log/"extra_status.csv",status+errors)
    finally:
        batch.report_csv(log/"extra_status.csv",status+errors)
        batch.report_csv(log/"extra_errors.csv",errors)
    if errors or len(status) != len(ids):
        raise RuntimeError(f"{len(errors)} hata: {log/'extra_errors.csv'}")
    return {v for v,_,_ in status}


def prepare(metadata, cache_root, version, reference, folder, archive, local, root, rules, geometry_zip):
    start = time.perf_counter()
    audit = batch.experiments.engine.SplitAudit(metadata)
    raw = resolve_raw(folder,archive,local,audit.rows,root/"full")
    ids = set(batch.reference_ids(audit,reference,rules))
    if any(audit.rows[v]["split"] != "train_val" for v in ids):
        raise ValueError("07 kapsamına test klibi karıştı.")
    cache = FeatureCache.open(cache_root,version)
    try:
        prepared = batch.prepare(metadata,cache_root,version,reference,raw,root,rules,geometry_zip)
    except Exception:
        errors = root/"mouth_batch/alignment_errors.csv"
        if errors.exists():
            print(pd.read_csv(errors).to_string(index=False))
        raise
    other = extras(set(audit.rows)-ids,cache,raw,root,rules)
    checked,arrays,features,_ = prepared
    if (set(features) != ids or set(features.channels[batch.CHANNEL]) != ids
            or other & ids or other | ids != set(audit.rows)):
        raise RuntimeError("El-ağız kapsamı tamamlanmadı.")
    print(f"Hazır {len(ids)+len(other)}/{TOTAL} · eğitim/doğrulama {len(ids)} · yalnız cache {len(other)}")
    return checked,arrays,features,time.perf_counter()-start


def results(prepared, reference, run):
    audit,_,features,_ = prepared
    cfg = batch.experiments.settings(reference,batch.CHANNEL,features.rules)
    if batch.experiments.engine.read_plan(run,cfg)["data"] != audit.signature:
        raise ValueError("Kayıtlı koşu farklı verilere ait.")
    rows, matrices = [], []
    for fold in batch.FOLD_IDS:
        old,_ = batch.previous.fold_result(reference,fold,audit)
        new,cm = batch.previous.fold_result(run,fold,audit)
        matrices.append(cm)
        for field in ("macro_f1","drowsiness_recall","false_positive_count","false_negative_count"):
            new["ref_"+field] = old[field]
            new["delta_"+field] = new[field]-old[field]
        rows.append(new)
    path = run/"fold_results.csv"
    table = pd.read_csv(path)
    if table.fold.tolist() != list(batch.FOLD_IDS):
        raise ValueError(f"Eksik veya çift fold: {path}")
    print(path)
    labels = ["Uyanık","Uykulu"]
    return pd.DataFrame(rows), pd.DataFrame(np.sum(matrices,axis=0),
        index=pd.Index(labels,name="Gerçek"),columns=pd.Index(labels,name="Tahmin"))

