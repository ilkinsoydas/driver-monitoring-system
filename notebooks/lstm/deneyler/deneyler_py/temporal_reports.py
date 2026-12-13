import csv
from html import escape
from uuid import uuid4
import pandas as pd
from sklearn.metrics import confusion_matrix
import efficientnet_mediapipe as exp
from IPython.display import HTML, display, update_display


class EpochTable:
    def __init__(self, root, folds):
        self.root = root
        self.rows = {}
        self.fold = None
        self.display_id = uuid4().hex
        self.notes = []
        for fold in folds:
            path = root / f"fold_{fold}" / "training_history.csv"
            if path.is_file():
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    for row in csv.DictReader(stream):
                        self.rows[fold, int(row["epoch"])] = row

    def render(self):
        columns = ("Fold", "Epoch", "Train Loss", "Val Loss", "Macro F1",
                   "Uykulu Recall", "Kaçırılan Klip (FN)", "Süre (sn)")
        head = "".join(
            f'<th style="position:sticky;top:0;z-index:1;background:#183348;color:white;'
            f'padding:9px 10px;text-align:right">{name}</th>' for name in columns)
        best = {}
        for key in sorted(self.rows):
            fold, epoch = key
            score = float(self.rows[key]["val_macro_f1"])
            # Eşitlikte checkpoint gibi ilk epoku koru.
            if fold not in best or score > best[fold][0]:
                best[fold] = (score, epoch)

        body = []
        for (fold, epoch), row in sorted(self.rows.items()):
            highlight = best[fold][1] == epoch
            color = "#c6f5de" if highlight else ("#f2f6fa" if epoch % 2 == 0 else "#ffffff")
            style = f"background:{color};color:#153246;font-weight:{700 if highlight else 400}"
            cells = [str(fold), str(epoch)]
            for field in ("train_loss", "val_loss", "val_macro_f1", "val_recall",
                          "val_false_negative_count", "seconds"):
                value = row[field]
                digits = 0 if field == "val_false_negative_count" else 2 if field == "seconds" else 4
                label = "—" if value in (None, "") else f"{float(value):.{digits}f}"
                cells.append(f'<span title="{escape(str(value))}">{label}</span>')
            body.append(f'<tr style="{style}">' + "".join(
                f'<td style="padding:6px 10px;text-align:right;background:inherit;color:inherit">{v}</td>'
                for v in cells) + "</tr>")
        visible = self.notes[:2] + [line for line in self.notes[2:] if line.startswith("İlk epoch")]
        if len(self.notes) > 2 and self.notes[-1] not in visible:
            visible.append(self.notes[-1])
        notes = "<br>".join(escape(line) for line in visible)
        if len(self.notes) > len(visible):
            details = "<br>".join(escape(line) for line in self.notes[2:])
            notes += f"<details><summary>Fold ve kayıt mesajları</summary>{details}</details>"
        return HTML(
            '<div style="font:13px/1.45 system-ui;overflow-wrap:anywhere">'
            f'{notes}<div style="margin:6px 0">Yeşil satır her fold’un en iyi Macro F1 değerini gösterir. '
            f'Kayıt sayısı {len(self.rows)}</div>'
            '<div style="height:320px;overflow:auto;border:1px solid #a6b9c8;border-radius:6px">'
            '<table style="width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;'
            'font-variant-numeric:tabular-nums;font-size:13px">'
            f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>')

    def log(self, message):
        prefix = f"{self.root.name} / fold_"
        if isinstance(message, dict) and "epoch" in message:
            self.rows[self.fold, int(message["epoch"])] = message
        elif isinstance(message, str) and message.startswith(prefix):
            self.fold = int(message[len(prefix):])
            self.notes.append(message)
        else:
            self.notes.append(str(message))
        update_display(self.render(), display_id=self.display_id)


def train_live(prepared, config, device, output, run_id):
    if prepared is None:
        raise RuntimeError("Önce cache doğrulamasını tamamla.")
    table = EpochTable(output / run_id, exp.FOLD_IDS)
    table.notes = [f"RUN_ID = {run_id} | Fold = {exp.FOLD_IDS} | Cihaz = {device}", str(config)]
    display(table.render(), display_id=table.display_id)
    return exp.train_all(prepared, config, device, output, run_id=run_id, log=table.log)


def combined_results(prepared, output, config, run_id):
    audit = prepared[0]
    root = output / run_id
    table = exp.summary(output, config, run_id=run_id)
    if len(table) != len(exp.FOLD_IDS):
        raise RuntimeError("Birleşik rapor için tüm fold’lar tamamlanmalı.")
    if exp.read_plan(root, config)["data"] != audit.signature:
        raise ValueError("Hazırlanan veri deneyle uyuşmuyor.")
    frames = []
    for fold in exp.FOLD_IDS:
        frame = pd.read_csv(root / f"fold_{fold}" / "validation_predictions.csv")
        expected = {r["video_id"]: r["true_label"] for r in audit.plans[fold][1]}
        if (frame.video_id.duplicated().any() or not frame.predicted_label.isin([0, 1]).all()
                or dict(zip(frame.video_id, frame.true_label)) != expected):
            raise ValueError(f"Fold {fold} doğrulama tahminleri uyuşmuyor.")
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    if predictions.video_id.duplicated().any() or set(predictions.video_id) != audit.eligible:
        raise ValueError("Birleşik doğrulama kapsamı eksik veya tekrarlı.")
    counts = confusion_matrix(predictions.true_label, predictions.predicted_label, labels=[0, 1])
    labels = ["Uyanık", "Uykulu"]
    matrix = pd.DataFrame(counts, index=pd.Index(labels, name="Gerçek"),
                          columns=pd.Index(labels, name="Tahmin"))
    return table, matrix


def show_results(prepared, output, config, run_id):
    table, matrix = combined_results(prepared, output, config, run_id)
    display(table.round(4))
    print(f"Doğrulama Macro F1 (ortalama ± örnek standart sapması) "
          f"{table.macro_f1.mean():.4f} ± {table.macro_f1.std(ddof=1):.4f}")
    print(f"Birleşik karışıklık matrisi · {matrix.to_numpy().sum()} klip")
    display(matrix)
    print(output / run_id / "fold_results.csv")
