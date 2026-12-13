"""Two independent fourth-channel experiments. Never extracts pilot data."""
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import efficientnet_mediapipe as engine
import mediapipe_only as previous
import mediapipe_durations as timing
import hand_pilot as pilot
from baseline_data import FOLD_IDS, digest
from mediapipe_hybrid import FeatureCache, file_sha, write_csv

RUNS = {"eye_candidate":"mediapipe_eye_motion_stacked_lstm_h64_allfolds_v1",
        "mouth_candidate":"mediapipe_hand_mouth_stacked_lstm_h64_allfolds_v1"}


class Inputs(dict):
    def __init__(self):
        super().__init__()
        self.channels = {name:{} for name in RUNS}


@dataclass(frozen=True, kw_only=True)
class GestureConfig(engine.LandmarkConfig):
    input_size: int = 4
    expected_width = 4
    channel: str
    rules: pilot.Rules

    def extend_sequences(self, train, validation, features):
        for dataset in (train, validation):
            for video, base in dataset.landmarks.items():
                extra = features.channels[self.channel][video]
                dataset.landmarks[video] = torch.cat((base,torch.from_numpy(extra[:,None])),1)
        return {"gesture_code":[file_sha(pilot.__file__),file_sha(__file__)]}


def settings(reference, channel, rules):
    if channel not in RUNS:
        raise ValueError(channel)
    ref = timing.settings(reference)
    params = {k:v for k,v in asdict(ref).items()
              if k not in ("input_size","interval_seconds","ear_threshold","mar_threshold")}
    return GestureConfig(**params, channel=channel, rules=rules)


def coverage(audit, root):
    rows = [{"video_id":v, "status":"missing"} for v in sorted(audit.eligible)
            if not pilot.geometry_path(root,v).is_file()]
    root.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=["video_id","status"]).to_csv(root/"missing_geometry.csv",index=False)
    if rows:
        raise RuntimeError(f"{len(rows)} klip eksik. Eğitim kapalı. Liste: {root/'missing_geometry.csv'}")


def prepare(metadata, cache_root, version, reference, hand_root, rules):
    start=time.perf_counter()
    audit=engine.SplitAudit(metadata)
    coverage(audit,hand_root)
    for fold in FOLD_IDS:
        previous.fold_result(reference,fold,audit)
    records=previous.read_json(timing.TIMING)
    cache=FeatureCache.open(cache_root,version)
    features=Inputs()
    errors,hashes=[],[]
    for video in tqdm(sorted(audit.eligible),desc="El ve EAR/MAR eşleşmesi"):
        try:
            path=cache.path(video)
            g=pilot.load_geometry(hand_root,video)
            with np.load(path,allow_pickle=False) as z:
                timing.check_timing(video,records[video],z["time_s"],z["frame"],z["source_sha"].item(),
                                    cache.spec["recipe"]["fps"])
                pilot.check_alignment(g,video,z["time_s"])
            raw,valid,seconds=cache.read(video,records[video]["source_sha"])
            features[video]=((raw,valid),file_sha(path),seconds)
            frame=pilot.score(g,raw[:,1],valid,rules)
            for name in RUNS:
                features.channels[name][video]=frame[name].to_numpy(dtype=np.float32)
            hashes.append((video,file_sha(pilot.geometry_path(hand_root,video))))
        except Exception as exc:
            errors.append({"video_id":video,"error":str(exc)})
    pd.DataFrame(errors,columns=["video_id","error"]).to_csv(hand_root/"alignment_errors.csv",index=False)
    if errors:
        raise RuntimeError(f"{len(errors)} eşleşme hatası: {hand_root/'alignment_errors.csv'}")
    expected=digest([audit.signature,version,previous.REFERENCE_ID,
                     [(v,data[1]) for v,data in features.items()]])
    for fold in FOLD_IDS:
        if previous.read_json(reference/f"fold_{fold}"/"config.json")["data"] != expected:
            raise ValueError(f"07 klip veya cache özeti farklı: fold {fold}")
    features.rules=rules
    audit.signature=digest([expected,hashes,asdict(rules)])
    return audit,None,features,time.perf_counter()-start


def train(prepared, reference, output, device, channel, rules):
    if rules != prepared[2].rules:
        raise ValueError("Kurallar değişti. Eşleştirmeyi tekrarla.")
    cfg=settings(reference,channel,rules)
    return engine.train_all(prepared,cfg,device,output/channel,run_id=RUNS[channel])


def compare(prepared, reference, output, channel):
    audit,_,features,_=prepared
    root=output/channel/RUNS[channel]
    cfg=settings(reference,channel,features.rules)
    if engine.read_plan(root,cfg)["data"] != audit.signature:
        raise ValueError("Deney verileri değişmiş.")
    rows=[]
    for fold in FOLD_IDS:
        old,_=previous.fold_result(reference,fold,audit)
        new,_=previous.fold_result(root,fold,audit)
        ids=[r["video_id"] for r in audit.plans[fold][1]]
        row={"fold":fold, "validation_clips":len(ids),
             "candidate_clips":sum(int((features.channels[channel][v]>0).any()) for v in ids)}
        for field in ("macro_f1","drowsiness_recall","false_positive_count","false_negative_count"):
            row["ref_"+field]=old[field]
            row[field]=new[field]
            row["delta_"+field]=new[field]-old[field]
        rows.append(row)
    write_csv(root/"paired_comparison.csv",rows)
    table=pd.DataFrame(rows)
    print(channel,"· ayrı aday klip",table.candidate_clips.sum(),"/",len(audit.eligible))
    return table

