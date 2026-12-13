"""Resumable SUST-DDD mouth-only cache for the four development folds of 07."""
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import os
import re
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import hand_experiments as experiments
import hand_pilot as pilot
import mediapipe_only as previous
import mediapipe_durations as timing
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha

CHANNEL = "mouth_candidate"
RUN_ID = experiments.RUNS[CHANNEL]
EXPECTED = 1639


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".partial") as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


def report_csv(path, rows):
    atomic_write(path, pd.DataFrame(rows, columns=["video_id","status","detail"]).to_csv(
        index=False).encode("utf-8-sig"))


def reference_ids(audit, reference, rules):
    experiments.settings(reference, CHANNEL, rules)
    ids = set(audit.eligible)
    if tuple(FOLD_IDS) != (0,1,2,3) or len(ids) != EXPECTED:
        raise ValueError(f"07 için dört fold ve {EXPECTED} klip bekleniyor. Bulunan {len(ids)}.")
    seen = set()
    for fold in FOLD_IDS:
        previous.fold_result(reference, fold, audit)
        train, val = audit.plans[fold]
        a, b = [{r["video_id"] for r in rows} for rows in (train, val)]
        if a & b or a | b != ids or b & seen or len(train)+len(val) != len(ids):
            raise ValueError(f"Fold {fold}: eğitim veya doğrulama kapsamı farklı.")
        seen.update(b)
    if seen != ids:
        raise ValueError("Doğrulama kapsamı eksik.")
    return sorted(ids)


def check_geometry(g, video, times, raw_path=None):
    pilot.check_alignment(g, video, times)
    if (g["schema"].item() != pilot.VERSION
            or not np.array_equal(g["face_ids"], pilot.FACE)
            or g["hand_model_sha"].item() != pilot.MODEL_SHA["hand"]
            or g["face_model_sha"].item() != pilot.MODEL_SHA["face"]
            or not re.fullmatch("[a-f0-9]{64}", g["raw_sha"].item())
            or np.isinf(g["face"]).any() or np.isinf(g["hands"]).any()
            or g["size"].shape != (2,) or min(g["size"]) <= 0):
        raise ValueError("Geometri sürümü, kaynak veya nokta şeması uyumsuz.")
    if raw_path is not None and raw_path.is_file() and pilot.sha(raw_path) != g["raw_sha"].item():
        raise ValueError("Ham klip SHA farklı. Eski geometri korundu.")


def import_pilots(archive, ids, root, raw_root, times):
    """Only import exact members after validation. Never replace existing cache files."""
    errors = []
    if archive is None or not archive.is_file():
        return errors
    with ZipFile(archive) as z:
        names = z.namelist()
        for v in ids:
            dest = pilot.geometry_path(root, v)
            name = dest.relative_to(root).as_posix()
            if name not in names or dest.exists() or v not in times:
                continue
            try:
                if names.count(name) != 1:
                    raise ValueError("Tekrarlanan pilot kaydı.")
                blob = z.read(name)
                with np.load(BytesIO(blob), allow_pickle=False) as g:
                    check_geometry(g, v, times[v], raw_root/v)
                atomic_write(dest, blob)
            except Exception as exc:
                errors.append((v,"invalid_pilot",str(exc)))
    return errors


def mouth_channel(g, raw, valid, rules, path, identity):
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            counts = data["mouth_candidate"]
            if (data["identity"].item() == identity and data["video_id"].item() == g["video_id"].item()
                    and np.array_equal(data["time_s"], g["target_s"]) and counts.shape == (100,)
                    and np.isin(counts, [-1,0,1]).all()):
                return counts.astype(np.float32)
    frame = pilot.score(g, raw[:,1], valid, rules, include_eye=False)
    counts = frame[CHANNEL].to_numpy(dtype=np.float32)
    buf = BytesIO()
    np.savez_compressed(buf, video_id=g["video_id"], time_s=g["target_s"],
                        mouth_candidate=counts, identity=identity)
    atomic_write(path, buf.getvalue())
    return counts


def prepare(metadata, cache_root, version, reference, raw_root, root, rules, archive=None):
    start = time.perf_counter()
    audit = experiments.engine.SplitAudit(metadata)
    ids = reference_ids(audit, reference, rules)
    records = previous.read_json(timing.TIMING)
    if records.keys() != set(ids):
        raise ValueError(f"Zaman metadata kapsamı farklı: {records.keys() ^ set(ids)}")
    log = root/"mouth_batch"
    missing = {v for v in ids if not (raw_root/v).is_file()}
    report_csv(log/"missing_raw.csv", [(v,"missing_raw",str(raw_root/v)) for v in sorted(missing)])
    print(f"07 ile eşleşen klip: {len(ids)} · ham video eksik: {len(missing)}")
    cache = FeatureCache.open(cache_root, version)
    features = experiments.Inputs()
    errors, times = [], {}
    for v in tqdm(ids,desc="07 EAR/MAR ve zaman kontrolü"):
        try:
            path = cache.path(v)
            with np.load(path, allow_pickle=False) as z:
                timing.check_timing(v,records[v],z["time_s"],z["frame"],z["source_sha"].item(),
                                    cache.spec["recipe"]["fps"])
                times[v] = z["time_s"]
            raw,valid,seconds = cache.read(v,records[v]["source_sha"])
            features[v] = ((raw,valid),file_sha(path),seconds)
        except Exception as exc:
            errors.append((v,"ear_mar",str(exc)))
    report_csv(log/"alignment_errors.csv", errors)
    if errors:
        raise RuntimeError(f"07 cache hataları: {len(errors)}. {log/'alignment_errors.csv'}")
    expected = digest([audit.signature,version,previous.REFERENCE_ID,
                       [(v, features[v][1]) for v in ids]])
    for fold in FOLD_IDS:
        if previous.read_json(reference/f"fold_{fold}"/"config.json")["data"] != expected:
            raise ValueError(f"Fold {fold}: 07 veri özeti farklı. Çıkarım başlatılmadı.")
    rejected = import_pilots(archive, ids, root, raw_root, times)
    report_csv(log/"rejected_pilots.csv",rejected)
    if rejected:
        print(f"{len(rejected)} pilot kaydı kullanılamadı. Ayrıntılar: {log/'rejected_pilots.csv'}")
    recipe = digest([asdict(rules),file_sha(pilot.__file__),file_sha(__file__)])
    channel_root = root/"mouth_channels"/recipe
    print("El-ağız kanalı",channel_root)
    status, hashes = [], []
    try:
        for v in tqdm(ids,desc="El-ağız cache"):
            dest = pilot.geometry_path(root,v)
            try:
                if dest.exists():
                    g = pilot.load_geometry(root,v)
                    check_geometry(g,v,times[v],raw_root/v)
                    action = "reused"
                elif v in missing:
                    status.append((v,"missing_raw","Geometri de yok."))
                    continue
                else:
                    with np.load(cache.path(v),allow_pickle=False) as z:
                        g = pilot.extract_one(v,raw_root,root,times[v],root/"models",npz=z)
                    check_geometry(g,v,times[v])
                    action = "created"
                (raw,valid),source,_ = features[v]
                # Hash arrays rather than ZIP timestamps so identical re-exports can resume.
                geometry = hashlib.sha256(g["face"].tobytes()+g["hands"].tobytes()).hexdigest()
                identity = digest([v,source,recipe,geometry,g["raw_sha"].item()])
                counts = mouth_channel(g,raw,valid,rules,channel_root/dest.name,identity)
                features.channels[CHANNEL][v] = counts
                hashes.append((v,identity,counts.tolist()))
                status.append((v,action,f"Aday kare: {int((counts==1).sum())}"))
            except Exception as exc:
                errors.append((v,"geometry_or_alignment",str(exc)))
                status.append((v,"error",str(exc)))
            finally:
                if len(status) and len(status)%25 == 0:
                    report_csv(log/"status.csv",status)
                    report_csv(log/"alignment_errors.csv",errors)
    finally:
        report_csv(log/"status.csv",status)
        report_csv(log/"alignment_errors.csv",errors)
    ready = len(features.channels[CHANNEL])
    print(pd.Series([r[1] for r in status]).value_counts().to_string())
    print(f"Hazır: {ready}/{len(ids)} · raporlar: {log}")
    if ready != len(ids) or errors:
        raise RuntimeError("Kapsam eksik. Raporları kontrol edip aynı hücreyi tekrar çalıştır.")
    features.rules = rules
    features.reference = expected
    audit.signature = digest([expected,hashes])
    return audit,None,features,time.perf_counter()-start


def train(prepared, reference, output, device, rules):
    if prepared is None:
        raise RuntimeError("Önce toplu cache hücresini tamamla.")
    audit,_,features,_ = prepared
    ids = reference_ids(audit,reference,rules)
    if set(features.channels[CHANNEL]) != set(ids) or features.rules != rules:
        raise ValueError("Kapsam veya kurallar değişti. Cache hücresini tekrar çalıştır.")
    for fold in FOLD_IDS:
        if previous.read_json(reference/f"fold_{fold}"/"config.json")["data"] != features.reference:
            raise ValueError(f"07 verisi değişti: fold {fold}")
    return experiments.train(prepared,reference,output,device,CHANNEL,rules)

