"""Read the processed MP4 video track timing tables without decoding frames."""
import csv
import hashlib
import json
from pathlib import Path
from struct import unpack_from


def boxes(data, wanted):
    offset = 0
    while offset < len(data):
        size, name = unpack_from(">I4s", data, offset)
        header = 8
        if size == 1:
            size = unpack_from(">Q", data, offset + 8)[0]
            header = 16
        if size == 0:
            size = len(data) - offset
        if size < header or offset + size > len(data):
            raise ValueError("Invalid MP4 atom")
        if name == wanted:
            yield data[offset + header:offset + size]
        offset += size


def one(data, name):
    result, = boxes(data, name)
    return result


def timing(path):
    data = memoryview(path.read_bytes())
    tracks = [one(t, b"mdia") for t in boxes(one(data, b"moov"), b"trak")]
    video, = [t for t in tracks if one(t, b"hdlr")[8:12] == b"vide"]
    header = one(video, b"mdhd")
    scale = unpack_from(">I", header, 20 if header[0] else 12)[0]
    table = one(one(video, b"minf"), b"stbl")
    stts = one(table, b"stts")
    runs = [unpack_from(">II", stts, 8 + i*8) for i in range(unpack_from(">I", stts, 4)[0])]
    step, = set(dt for count, dt in runs)
    count = sum(n for n, dt in runs)
    offsets = [0] * count
    for ctts in boxes(table, b"ctts"):
        offsets = []
        for i in range(unpack_from(">I", ctts, 4)[0]):
            n, off = unpack_from(">Ii" if ctts[0] else ">II", ctts, 8 + i*8)
            offsets.extend([off]*n)
    pts = sorted(i*step + off for i, off in enumerate(offsets))
    if len(pts) != count or any(b-a != step for a, b in zip(pts, pts[1:])):
        raise ValueError(f"Nonuniform timestamps: {path}")
    return dict(source_sha=hashlib.sha256(data).hexdigest(), frames=count, ticks=step, timescale=scale)


if __name__ == "__main__":
    records = {}
    with Path("data/metadata/preprocessing_results.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            if row["quality_status"] == "passed":
                records[row["video_path"]] = timing(Path(row["saved_path"]))
    print(len(records), {(v["frames"],v["ticks"]/v["timescale"]) for v in records.values()})
    Path(__file__).with_name("processed_timing.json").write_text(json.dumps(records,sort_keys=True),encoding="utf8")
