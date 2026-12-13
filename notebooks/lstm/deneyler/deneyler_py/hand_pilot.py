"""SUST-DDD raw-frame gesture pilot. Feature extraction is restricted to selected clips."""
from dataclasses import dataclass, asdict
from pathlib import Path
from contextlib import ExitStack
from collections import deque
import hashlib
import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd

FACE = [234, 454, 33, 133, 362, 263, 78, 308, 13, 14]
TIPS = [4, 8, 12, 16, 20]
VERSION = "raw_xy_v1"
MODEL_SHA = {"hand": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
             "face": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(video):
    return hashlib.sha256(video.encode()).hexdigest()


def model_file(root, kind):
    from urllib.request import urlretrieve
    name = kind + "_landmarker"
    path = Path(root) / (name + ".task")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".partial")
        urlretrieve(f"https://storage.googleapis.com/mediapipe-models/{name}/{name}/float16/1/{name}.task", tmp)
        if sha(tmp) != MODEL_SHA[kind]:
            raise ValueError(f"Model SHA farklı: {name}")
        tmp.replace(path)
    if sha(path) != MODEL_SHA[kind]:
        raise ValueError(f"Model SHA farklı: {path}")
    return path


def geometry_path(root, video):
    return Path(root) / VERSION / (key(video) + ".npz")


def load_geometry(root, video):
    with np.load(geometry_path(root, video), allow_pickle=False) as data:
        g = dict(data)
    if g["video_id"].item() != video or g["schema"].item() != VERSION:
        raise ValueError(f"El cache kimliği farklı: {video}")
    return g


def check_alignment(g, video, times):
    fps = float(g["fps"])
    expected = np.floor(times * fps + .5).astype(int)
    if (g["video_id"].item() != video or not np.isfinite(fps) or fps <= 0
            or len(times) != 100 or np.any(np.diff(times) <= 0)
            or not np.array_equal(expected, g["raw_index"])
            or not (np.diff(expected) > 0).all()
            or not np.allclose(g["target_s"], times, atol=1e-7, rtol=0)
            or not np.allclose(g["raw_s"], expected/fps, atol=1e-7, rtol=0)
            or np.max(abs(g["raw_s"]-times)) > .5/fps + 1e-7
            or g["face"].shape != (len(times),len(FACE),2)
            or g["hands"].shape != (len(times),2,21,2)):
        raise ValueError(f"Klip, zaman veya geometri eşleşmedi: {video}")


def reusable_face(data, indices, raw_sha, size):
    # Only accept an explicit raw-coordinate contract. Cropped XY alone is ambiguous.
    if data is None:
        return None
    fields = set(data)
    if not {"raw_sha", "raw_index"}.issubset(fields):
        return None
    if data["raw_sha"].item() != raw_sha or not np.array_equal(data["raw_index"], indices):
        raise ValueError("Kayıtlı ham yüz geometrisinin kaynak veya kare bilgisi farklı.")
    for name in ("face_xy_raw_px", "face_xy_raw_normalized", "face_xy_crop_normalized"):
        if name not in fields:
            continue
        xy = np.asarray(data[name], float)
        if xy.ndim != 3 or xy.shape[0] != len(indices) or xy.shape[1] <= max(FACE) or xy.shape[2] < 2:
            raise ValueError(f"Geçersiz yüz koordinat şeması: {name}")
        points = xy[:, FACE, :2].copy()
        if name == "face_xy_raw_normalized":
            points *= size
        if name == "face_xy_crop_normalized":
            if "crop_xywh_raw_px" not in fields:
                return None
            box = np.asarray(data["crop_xywh_raw_px"], float)
            if box.shape != (len(indices),4) or np.any(box[:,2:] <= 0):
                raise ValueError("Kırpma kutuları geçersiz.")
            points = points*box[:,None,2:] + box[:,None,:2]
        return points.astype(np.float32)
    return None


def extract_one(video, raw_root, root, times, models, npz=None, face_model=None):
    path = Path(raw_root) / video
    if not path.resolve().is_relative_to(Path(raw_root).resolve()) or not path.is_file():
        raise FileNotFoundError(path)
    dest = geometry_path(root, video)
    raw_sha = sha(path)
    if dest.exists():
        g = load_geometry(root, video)
        check_alignment(g, video, times)
        if g["raw_sha"].item() != raw_sha:
            raise ValueError(f"Ham video değişmiş, mevcut cache korunuyor: {video}")
        return g
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(path))
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = np.array([cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT)],int)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or min(size) <= 0:
            raise ValueError(f"Video metadata hatası: {video}")
        indices = np.floor(times*fps + .5).astype(int)
        if len(indices) != 100 or indices[0] != 0 or np.any(np.diff(indices) <= 0):
            raise ValueError(f"Örnekleme hatası: {video}")
        face = reusable_face(npz, indices, raw_sha, size)
        source = "cache"
        detector = None
        if face is None:
            print(video, "Ham koordinat veya dönüşüm eksik. Pilot Face Landmarker.")
            source = "pilot_face_landmarker"
            face_path = face_model or model_file(models,"face")
            if sha(face_path) != MODEL_SHA["face"]:
                raise ValueError("Face Landmarker sürümü farklı.")
            detector = stack.enter_context(vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(face_path)),
                                             running_mode=vision.RunningMode.VIDEO, num_faces=1)))
            face = np.full((len(times),len(FACE),2), np.nan, np.float32)
        hand = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_file(models,"hand"))),
                                         running_mode=vision.RunningMode.VIDEO, num_hands=2)))
        hands = np.full((len(times),2,21,2),np.nan,np.float32)
        i = 0
        for j in range(indices[-1]+1):
            if not cap.grab():
                raise ValueError(f"{video} eksik ham kare {j}")
            if j != indices[i]:
                continue
            ok, bgr = cap.retrieve()
            if not ok or tuple(size) != bgr.shape[1::-1]:
                raise ValueError(f"{video} okunamayan kare {j}")
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            ms = round(1000*j/fps)
            if detector is not None:
                found = detector.detect_for_video(image, ms).face_landmarks
                if found:
                    face[i] = np.array([(found[0][k].x,found[0][k].y) for k in FACE])*size
            for h,points in enumerate(hand.detect_for_video(image, ms).hand_landmarks):
                hands[i,h] = np.array([(p.x,p.y) for p in points])*size
            i += 1
        g = dict(video_id=np.array(video), schema=np.array(VERSION), raw_sha=np.array(raw_sha),
                 fps=np.array(fps), size=size, raw_index=indices, raw_s=indices/fps,
                 target_s=times, face=face, hands=hands, face_source=np.array(source),
                 face_ids=np.array(FACE), mediapipe=np.array(mp.__version__),
                 hand_model_sha=np.array(MODEL_SHA["hand"]), face_model_sha=np.array(MODEL_SHA["face"]))
        check_alignment(g, video, times)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".partial",delete=False) as f:
            np.savez_compressed(f,**g)
        os.replace(f.name,dest)
        return g



@dataclass(frozen=True)
class Rules:
    eye_near: float = .19
    eye_hold_s: float = .4
    eye_window_s: float = 1.2
    stroke: float = .045
    reversals: int = 2
    hand_motion: float = .035
    mouth_near: float = .22
    approach: float = .10
    approach_s: float = .6
    mouth_hold_s: float = .3
    mar_open: float = .35
    mar_rise: float = .16
    mar_lookback_s: float = 1.3
    mar_max_age_s: float = .5
    mar_min_samples: int = 2
    wrist_step: float = .65

    def __post_init__(self):
        if not all(np.isfinite(x) and x > 0 for x in asdict(self).values()):
            raise ValueError("Eşikler pozitif ve sonlu olmalı.")
        if self.eye_window_s < self.eye_hold_s or self.mar_max_age_s > self.mar_lookback_s:
            raise ValueError("Süre penceresi yetersiz.")


def oscillates(history, rules):
    # Count alternating excursions along the same axis. The finger itself must
    # move in the image, in the same direction as its eye-relative displacement.
    if len(history) < rules.reversals+2:
        return False
    if history[-1][0]-history[0][0] < rules.eye_hold_s-1e-7:
        return False
    _, fingers, eyes, widths = zip(*history)
    width = np.median(widths)
    hand = np.asarray(fingers)/width
    relative = hand-np.asarray(eyes)/width
    for axis in range(2):
        sign, anchor, changes = 0, 0, 0
        for j in range(1,len(relative)):
            a = relative[j,axis]-relative[anchor,axis]
            b = hand[j,axis]-hand[anchor,axis]
            if abs(a) >= rules.stroke and b*np.sign(a) >= rules.hand_motion:
                if sign and sign != np.sign(a):
                    changes += 1
                anchor, sign = j, np.sign(a)
            elif sign*a > 0 and sign*b > 0:
                anchor = j
            if changes >= rules.reversals:
                return True
    return False


def prior_opening(times, mar, valid, i, rules):
    # Only use preceding valid observations. A high MAR alone is insufficient.
    age = times[i]-times[:i]
    ids = np.flatnonzero(valid[:i] & np.isfinite(mar[:i]) & (age <= rules.mar_lookback_s+1e-7))
    if len(ids) < rules.mar_min_samples+1 or age[ids[-1]] > rules.mar_max_age_s+1e-7:
        return False
    recent = mar[ids[-rules.mar_min_samples:]]
    low = np.min(mar[ids[:-rules.mar_min_samples]])
    return bool(np.all(recent >= rules.mar_open) and low < rules.mar_open
                and recent.min()-low >= rules.mar_rise)


def score(g, mar, valid, rules, *, include_eye=True):
    times = g["target_s"]
    mar, valid = np.asarray(mar, float), np.asarray(valid, bool)
    if len(mar) != len(times) or valid.shape != mar.shape:
        raise ValueError("MAR ve ham klip zamanları farklı.")
    tracks, next_track, rows = {}, 0, []
    eye_runs, mouth_runs, paths = {}, {}, {}
    step = np.median(np.diff(times))
    for i, (t, face, hands) in enumerate(zip(times,g["face"],g["hands"],strict=True)):
        width = np.linalg.norm(face[0]-face[1])
        width_ok = np.isfinite(width) and width > 1
        eyes = np.stack((face[2:4].mean(0),face[4:6].mean(0)))
        mouth = face[6:10].mean(0)
        eyes_ok = width_ok and np.isfinite(eyes).all()
        mouth_ok = width_ok and np.isfinite(mouth).all()
        eye_score, mouth_score = (0 if eyes_ok else -1), (0 if mouth_ok else -1)
        if i and t-times[i-1] > 1.5*step:
            tracks, eye_runs, mouth_runs, paths = {}, {}, {}, {}
        live, nearest_eye, nearest_mouth = {}, np.inf, np.inf
        visible = [h for h in hands if np.isfinite(h).all()]
        if width_ok:
            # One-to-one nearest-wrist assignment; never join two fingers or two eyes.
            pairs = sorted((np.linalg.norm(h[0]-w)/width,j,k)
                           for j,h in enumerate(visible) for k,w in tracks.items())
            assigned = {}
            for dist,j,k in pairs:
                if dist <= rules.wrist_step and j not in assigned and k not in assigned.values():
                    assigned[j] = k
            for j,h in enumerate(visible):
                k = assigned.get(j)
                if k is None:
                    next_track += 1
                    k = next_track
                live[k] = h[0]
                if include_eye and eyes_ok:
                    for tip in TIPS:
                        distances = np.linalg.norm(eyes-h[tip],axis=1)/width
                        side = int(np.argmin(distances))
                        dist = distances[side]
                        nearest_eye = min(nearest_eye,dist)
                        if dist <= rules.eye_near:
                            key_ = (k,tip,side)
                            run = eye_runs.setdefault(key_,deque())
                            run.append((t,h[tip],eyes[side],width))
                            while run and t-run[0][0] > rules.eye_window_s+1e-7:
                                run.popleft()
                            if oscillates(run,rules):
                                eye_score = 1
                if mouth_ok:
                    points = h[[4,5,6,8,9,10,12,13,14,16,17,18,20]]
                    distances = np.linalg.norm(points-mouth,axis=1)/width
                    dist = distances.min()
                    nearest_mouth = min(nearest_mouth,dist)
                    history = paths.setdefault(k,deque())
                    while history and t-history[0][0] > rules.approach_s+1e-7:
                        history.popleft()
                    if dist <= rules.mouth_near:
                        if k not in mouth_runs:
                            mouth_runs[k] = (t, prior_opening(times,mar,valid,i,rules), False)
                        started, opened, approached = mouth_runs[k]
                        # The first fingertip may already cover the lips when the palm enters.
                        # Require the SAME point to have moved closer, including in image space.
                        if opened and not approached and t-started <= rules.approach_s:
                            for _,old_dist,p in history:
                                movement = np.linalg.norm(p-mouth,axis=1)/width - distances
                                if np.any((old_dist > rules.mouth_near) & (distances <= rules.mouth_near)
                                          & (old_dist-distances >= rules.approach)
                                          & (movement >= rules.hand_motion)):
                                    approached = True
                                    break
                            mouth_runs[k] = (started,opened,approached)
                        if opened and approached and t-started+step >= rules.mouth_hold_s-1e-7:
                            mouth_score = 1
                    else:
                        mouth_runs.pop(k,None)
                    history.append((t,distances,points))
        tracks = live
        eye_runs = {k:r for k,r in eye_runs.items() if r and r[-1][0]==t}
        paths = {k:r for k,r in paths.items() if k in live and mouth_ok}
        mouth_runs = {k:r for k,r in mouth_runs.items() if k in paths}
        rows.append(dict(video_id=g["video_id"].item(),frame=i,time_s=t,raw_frame=g["raw_index"][i],
                         raw_s=g["raw_s"][i],mar=mar[i] if valid[i] else np.nan,
                         landmark_ok=bool(valid[i]),hand_detected=bool(visible),
                         eye_measured=bool(eyes_ok),mouth_measured=bool(mouth_ok),
                         eye_distance=nearest_eye if np.isfinite(nearest_eye) else np.nan,
                         mouth_distance=nearest_mouth if np.isfinite(nearest_mouth) else np.nan,
                         eye_candidate=eye_score,mouth_candidate=mouth_score))
    return pd.DataFrame(rows)


def intervals(frame):
    result = []
    for channel in ("eye_candidate","mouth_candidate"):
        hits = frame.loc[frame[channel]==1]
        if hits.empty:
            continue
        for _, segment in hits.groupby(hits.frame.diff().ne(1).cumsum()):
            result.append(dict(video_id=frame.video_id.iloc[0], candidate=channel,
                               first_frame=int(segment.frame.iloc[0]), last_frame=int(segment.frame.iloc[-1]),
                               first_s=segment.time_s.iloc[0], last_s=segment.time_s.iloc[-1]))
    return pd.DataFrame(result,columns=["video_id","candidate","first_frame","last_frame","first_s","last_s"])



def inspect_cache(cache, videos, metadata):
    print("Metadata dosyaları:", [p.name for p in Path(metadata).glob("*.csv")])
    print("Ön işleme alanları:", list(pd.read_csv(Path(metadata)/"preprocessing_results.csv",
                                                sep=";", nrows=0).columns))
    for v in videos:
        path = cache.path(v)
        if not path.exists():
            print(v,"NPZ eksik")
            continue
        with np.load(path,allow_pickle=False) as z:
            print(v, {name:z[name].shape for name in z.files})
            if not any(k in z.files for k in ("face_xy_raw_px","face_xy_raw_normalized","face_xy_crop_normalized")):
                print("Göz/dudak XY yok. Ham karede yüz tespiti gerekecek.")


def render(g, frame, raw_root, output):
    """Full sampled clip at the cache cadence, with synchronized landmark overlays."""
    import subprocess
    import shutil
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    video = g["video_id"].item()
    cap = cv2.VideoCapture(str(Path(raw_root)/video))
    w,h = g["size"]
    scale = min(860/w,640/h)
    w,h = int(w*scale)//2*2,int(h*scale)//2*2
    border = 64
    fps = 1/np.median(np.diff(g["target_s"]))
    args = [exe,"-loglevel","error","-y","-f","rawvideo","-pixel_format","bgr24","-video_size",
            f"{w}x{h+border}","-framerate",str(fps),"-i","-","-c:v","libx264","-crf","20",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        try:
            k=0
            for i,row in frame.iterrows():
                while k<=row.raw_frame:
                    if not cap.grab():
                        raise ValueError(f"Önizleme karesi eksik: {video} / {k}")
                    k+=1
                ok,im=cap.retrieve()
                if not ok:
                    raise ValueError(video)
                im=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
                for group,color in [(g["face"][i],(30,245,255)),(g["hands"][i].reshape(-1,2),(60,255,70))]:
                    for point in group:
                        if np.isfinite(point).all():
                            xy=tuple(np.rint(point*scale).astype(int))
                            cv2.circle(im,xy,4,(0,0,0),-1)
                            cv2.circle(im,xy,2,color,-1)
                im=cv2.copyMakeBorder(im,0,border,0,0,cv2.BORDER_CONSTANT,value=(32,27,20))
                cv2.putText(im,f"#{i:02d}   {row.time_s:.1f}s   raw {row.raw_frame}   MAR {row.mar:.2f}",
                            (8,h+22),0,.46,(255,255,255),1,cv2.LINE_AA)
                for j,(title,val) in enumerate([("Eye",row.eye_candidate),("Mouth",row.mouth_candidate)]):
                    label={-1:"unknown",0:"-",1:"candidate"}[val]
                    cv2.putText(im,title+": "+label,(8+j*w//2,h+49),0,.45,
                                (50,160,255) if val==1 else (230,230,230),1,cv2.LINE_AA)
                proc.stdin.write(im.tobytes())
        finally:
            cap.release()
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg çıktı hatası: {output}")


def plot(frame, rules):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(3,1,sharex=True,figsize=(11,5.6),height_ratios=[2,2,1],layout="constrained")
    x=frame.time_s
    dt=np.median(np.diff(x))
    axes[0].plot(x,frame.mar,color="#154966",label="Geçerli MAR")
    axes[0].axhline(rules.mar_open,ls="--",color="#b74418",label="Açılma eşiği")
    axes[0].set_title(frame.video_id.iloc[0],loc="left")
    axes[0].set_ylabel("MAR")
    axes[0].legend(loc="upper right",ncol=2)
    for j,(name,title,color,limit) in enumerate([("eye","Göz","#006f70",rules.eye_near),
                                                 ("mouth","Ağız","#bf4a16",rules.mouth_near)]):
        axes[1].plot(x,frame[name+"_distance"],color=color,label=title)
        axes[1].axhline(limit,ls=":",color=color)
        for t,flag in zip(x,frame[name+"_candidate"]):
            if flag:
                axes[2].broken_barh([(t,dt)],(j-.33,.66),facecolors=color if flag==1 else "#a5acb2")
    axes[1].set_ylabel("Mesafe / yüz eni")
    axes[1].legend(loc="upper right",ncol=2)
    axes[2].set_yticks([0,1],["Göz","Ağız"])
    axes[2].set(xlabel="Saniye · renkli = aday, gri = ölçülemedi",xlim=(0,x.iloc[-1]+dt),ylim=(-.5,1.5))
    return fig


def save_review(g, frame, root, raw_root, rules, source):
    from matplotlib import pyplot as plt
    v=g["video_id"].item()
    folder=Path(root)/"reviews"/source/key(v)
    folder.mkdir(parents=True,exist_ok=True)
    frame.to_csv(folder/"frames.csv",index=False)
    intervals(frame).to_csv(folder/"candidate_intervals.csv",index=False)
    (folder/"settings.json").write_text(json.dumps(dict(video_id=v, source=source, rules=asdict(rules)),
                                                  indent=2),encoding="utf8")
    fig=plot(frame,rules)
    fig.savefig(folder/"timeline.png",dpi=115)
    plt.close(fig)
    render(g,frame,raw_root,folder/"preview.mp4")
    return folder


def run_pilot(videos, audit, cache, raw_root, root, rules, timing_path):
    from IPython.display import display, Video, Image
    import mediapipe_durations as timing
    if not 1 <= len(videos) <= 12 or len(set(videos)) != len(videos):
        raise ValueError("Pilot için 1–12 benzersiz klip seç.")
    records=json.loads(Path(timing_path).read_text(encoding="utf8"))
    rows=[]
    for v in videos:
        try:
            if v not in audit.eligible:
                raise ValueError("Uygun SUST-DDD train_val klibi değil.")
            with np.load(cache.path(v),allow_pickle=False) as data:
                times=data["time_s"]
                timing.check_timing(v,records[v],times,data["frame"],data["source_sha"].item(),
                                    cache.spec["recipe"]["fps"])
                raw,valid,_=cache.read(v,records[v]["source_sha"])
                g=extract_one(v,raw_root,root,times,Path(root)/"models",npz=data)
            frame=score(g,raw[:,1],valid,rules)
            folder=save_review(g,frame,root,raw_root,rules,"cache07")
            print(v, "· sarı yüz, yeşil el · sıfır tabanlı kareler")
            display(Video(str(folder/"preview.mp4"),embed=True,width=620))
            display(Image(filename=str(folder/"timeline.png"),width=920))
            display(intervals(frame))
            rows.append(dict(video_id=v,status="ok", eye_frames=int(frame.eye_candidate.eq(1).sum()),
                             mouth_frames=int(frame.mouth_candidate.eq(1).sum()),
                             hand_frames=int(frame.hand_detected.sum()),
                             missing_face=int((~frame.eye_measured | ~frame.mouth_measured).sum())))
        except Exception as exc:
            print(v,repr(exc))
            rows.append(dict(video_id=v,status=str(exc)))
    Path(root).mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(rows)
    result.to_csv(Path(root)/"pilot_status.csv",index=False)
    return result

