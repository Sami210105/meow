import argparse
import fcntl
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import sqlite3
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from scipy.signal import resample_poly

WORKERS = 4
STOP = threading.Event()
PLAN = json.loads(
    Path(__file__).parents[2].joinpath("configs", "sources.json").read_text()
)
H = 16000 * 3600


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(s, name, p):
    u = f"https://huggingface.co/datasets/{s['repo']}/resolve/{s['sha']}/{name}"
    headers = {}
    if s["repo"] == "ai4bharat/IndicVoices" and os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    for n in range(7):
        if STOP.is_set():
            raise InterruptedError("Paused")
        try:
            meta = requests.head(u, headers=headers, timeout=45)
            if meta.status_code in (401, 403):
                raise PermissionError("Access required: " + s["repo"])
            meta.raise_for_status()
            size = int(meta.headers["x-linked-size"])
            sha = meta.headers["x-linked-etag"].strip('"')
            start = p.stat().st_size if p.exists() else 0
            if start > size:
                p.unlink()
                start = 0
            if shutil.disk_usage(p.parent).free < size - start + 1_500_000_000:
                raise OSError("Low disk space. Free space and resume.")
            if start < size:
                with requests.get(
                    u,
                    headers={**headers, "Range": f"bytes={start}-"},
                    stream=True,
                    timeout=(45, 120),
                ) as r:
                    r.raise_for_status()
                    if r.status_code == 206 and not r.headers.get(
                        "content-range", ""
                    ).startswith(f"bytes {start}-"):
                        raise ValueError("Wrong byte range")
                    with p.open("ab" if r.status_code == 206 else "wb") as f:
                        for b in r.iter_content(1024**2):
                            if STOP.is_set():
                                raise InterruptedError("Paused")
                            f.write(b)
            if p.stat().st_size != size:
                raise ValueError("Incomplete transfer")
            if check(p) != sha:
                p.unlink()
                raise ValueError("SHA256 mismatch")
            return
        except (requests.RequestException, ValueError, KeyError) as ex:
            print(name, type(ex).__name__, "retry", n + 1, flush=True)
            if n == 6:
                raise RuntimeError(
                    "Download failed. Re-run to resume " + name
                ) from None
            STOP.wait(min(2**n, 30))


def decode(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000 and len(x):
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g)
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")


def setup(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "progress.sqlite")
    db.executescript("""
 CREATE TABLE IF NOT EXISTS clips(hash TEXT PRIMARY KEY,k TEXT,split TEXT,n INTEGER,mix INTEGER,meta TEXT);
 CREATE INDEX IF NOT EXISTS src ON clips(k,split);
 CREATE TABLE IF NOT EXISTS done(job TEXT PRIMARY KEY);
 CREATE TABLE IF NOT EXISTS review(job TEXT,i INTEGER,reason TEXT,PRIMARY KEY(job,i));
 CREATE TABLE IF NOT EXISTS config(v TEXT);
 CREATE TABLE IF NOT EXISTS speakers(id TEXT PRIMARY KEY,split TEXT);
 """)
    return db


def add(db, root, k, job, i, r, b):
    raw = r.get("text") or r.get("transcript") or r.get("transcription") or ""
    text = " ".join(unicodedata.normalize("NFC", raw).split())
    if not any(c.isalnum() for c in text):
        return "empty_label"
    try:
        x = b if isinstance(b, np.ndarray) else decode(b)
        if x is None:
            return "decode"
    except sf.LibsndfileError:
        return "decode"
    if not x.any():
        return "silence"
    if k != "coshe" and not k.startswith("local_") and not 4000 <= len(x) <= 480000:
        return "duration"
    h = digest(x.tobytes())
    if db.execute("select 1 from clips where hash=?", (h,)).fetchone():
        return "duplicate"
    uid = str(
        r.get("utterance_id")
        or r.get("segment_id")
        or r.get("audio_file_name")
        or r.get("id")
        or r.get("file_name")
        or i
    )
    sp = r.get("speaker_id", r.get("speaker_name"))
    if k.startswith("spring"):
        sp = uid.split("_")[0]
    group = (
        "spring" if k.startswith("spring") else "iv" if k in ["hindi", "marathi"] else k
    )
    local = k.startswith("local_")
    if local:
        group = r["source"]
    if k != "coshe" and (sp is None or not str(sp).strip()):
        return "missing_speaker"
    speaker = f"{group}/{sp}" if sp is not None else None
    split = (
        "eval"
        if k == "coshe"
        else ("dev" if int(digest(speaker.encode())[:8], 16) % 100 < 3 else "train")
    )
    if local:
        split = r["split"]
    if speaker:
        db.execute("insert or ignore into speakers values(?,?)", (speaker, split))
        if (
            db.execute("select split from speakers where id=?", (speaker,)).fetchone()[
                0
            ]
            != split
        ):
            raise ValueError("Speaker leakage " + speaker)
    mix = bool(
        re.search("[a-zA-Z]", text)
        and any("\u0900" <= c <= "\u097f" and c.isalpha() for c in text)
    )
    rel = f"audio/{h[:2]}/{h}.flac"
    path = root / rel
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    sf.write(tmp, x, 16000, format="FLAC", subtype="PCM_16")
    tmp.replace(path)
    meta = {
        "source": r["source"] if local else PLAN[k]["repo"],
        "bucket": k,
        "origin": job,
        "row": i,
        "id": uid,
        "speaker": speaker,
        "split": split,
        "audio_filepath": rel,
        "duration": len(x) / 16000,
        "short": len(x) < 16000,
        "mixed_script": mix,
        "raw_text": raw,
        "text": text,
        "pcm_sha256": h,
        "clipped_fraction": float(np.mean((x == -32768) | (x == 32767))),
    }
    db.execute(
        "insert into clips values(?,?,?,?,?,?)",
        (h, k, split, len(x), mix, json.dumps(meta, ensure_ascii=False)),
    )
    return None


def amount(db, k):
    return db.execute(
        "select coalesce(sum(n),0) from clips where k=? and split='train'", (k,)
    ).fetchone()[0]


def decoded(row):
    r, b = row
    try:
        return r, decode(b)
    except sf.LibsndfileError:
        return r, None


def parallel(rows):
    rows = iter(rows)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while batch := list(islice(rows, WORKERS * 2)):
            yield from pool.map(decoded, batch)


def ingest(db, root, k, job, rows, limit):
    if db.execute("select 1 from done where job=?", (job,)).fetchone():
        return
    n = amount(db, k)
    with db:
        for i, (r, b) in enumerate(parallel(rows)):
            if limit and n >= limit:
                break
            if i % 256 == 0 and shutil.disk_usage(root).free < 1_000_000_000:
                raise OSError("Low disk space")
            err = "decode" if b is None else add(db, root, k, job, i, r, b)
            if err:
                db.execute("insert into review values(?,?,?)", (job, i, err))
            else:
                n += db.execute(
                    "select case when split='train' then n else 0 end from clips where rowid=last_insert_rowid()"
                ).fetchone()[0]
        db.execute("insert into done values(?)", (job,))
    print(job, round(n / H, 3), "train hours", flush=True)


def parquet(p):
    for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
        for r in batch.to_pylist():
            a = r.pop("audio", None) or r.pop("audio_filepath")
            if not a["bytes"]:
                raise ValueError("External audio required")
            yield r, a["bytes"]


def export(db, root):
    report = {}
    for split in ["train", "dev", "test", "eval"]:
        tmp = root / (split + ".tmp")
        with tmp.open("w") as f:
            for (line,) in db.execute("select meta from clips where split=?", (split,)):
                print(line, file=f)
        tmp.replace(root / (split + ".jsonl"))
        report[split] = {
            k: {"clips": c, "hours": n / H, "mixed_script_hours": m / H}
            for k, c, n, m in db.execute(
                "select k,count(*),sum(n),sum(n*mix) from clips where split=? group by k",
                (split,),
            )
        }
    report["review"] = dict(
        db.execute("select reason,count(*) from review group by reason")
    )
    with (root / "review.jsonl").open("w") as f:
        for job, i, reason in db.execute("select * from review"):
            print(json.dumps({"origin": job, "row": i, "reason": reason}), file=f)
    total = sum(s["hours"] for s in report["train"].values())
    report["train_hours"] = total
    report["missing_hours"] = max(0, 200 - total)
    report["source_shortfall_hours"] = {
        k: max(
            0,
            s["hours"]
            - (amount(db, k) + (amount(db, "local_train") if k == "marathi" else 0))
            / H,
        )
        for k, s in PLAN.items()
        if s["hours"]
    }
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return total


def localrows(file, split):
    with file.open() as f:
        for line in f:
            r = json.loads(line)
            if r["split"] not in ("train", "dev", "test"):
                raise ValueError("Bad local split")
            if r["split"] == split:
                if not r.get("source") or not str(r.get("speaker_id", "")).strip():
                    raise ValueError("Missing source/speaker")
                yield r, (file.parent / r["audio_filepath"]).read_bytes()


def process(db, root, targets, threads):
    # One shard per active source, deterministic merge. Only main thread writes SQLite.
    blocked = set()

    def pending(k):
        for name in PLAN[k]["files"]:
            job = k + "/" + name
            p = root / (digest(job.encode()) + ".part")
            if db.execute("select 1 from done where job=?", (job,)).fetchone():
                p.unlink(missing_ok=True)
            else:
                yield name, job, p

    queues = {k: iter(pending(k)) for k in targets}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        while queues:
            jobs = []
            for k, q in list(queues.items()):
                if targets[k] and amount(db, k) >= targets[k]:
                    del queues[k]
                    continue
                item = next(q, None)
                if item is None:
                    del queues[k]
                    continue
                name, job, p = item
                print("Fetching", job, flush=True)
                jobs.append((k, job, p, pool.submit(download, PLAN[k], name, p)))
                if len(jobs) >= threads:
                    break
            for k, job, p, future in jobs:
                try:
                    future.result()
                except PermissionError as e:
                    if "Access required:" not in str(e):
                        raise
                    print(e, flush=True)
                    blocked.add(k)
                    del queues[k]
                    continue
                ingest(db, root, k, job, parquet(p), targets[k])
                p.unlink()
                queues[k] = queues.pop(k)
    return blocked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--local", type=Path)
    ap.add_argument(
        "--coshe",
        action="store_true",
        help="Include optional noncommercial evaluation data",
    )
    ap.add_argument(
        "--report", action="store_true", help="Re-export committed progress only"
    )
    global WORKERS
    ap.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    args = ap.parse_args()
    WORKERS = args.threads

    def pause(signum, frame):
        STOP.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, pause)
    signal.signal(signal.SIGTERM, pause)
    root = args.directory
    root = root.resolve()
    if not root.parent.is_dir():
        ap.error("Create or mount parent directory first")
    root.mkdir(exist_ok=True)
    lock = (root / ".build.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error("Another builder is writing this directory")
    db = setup(root)
    if args.report:
        export(db, root)
        return
    conf = json.dumps(
        [PLAN, args.coshe, check(args.local) if args.local else None], sort_keys=True
    )
    old = db.execute("select v from config").fetchone()
    if old and old[0] != conf:
        raise ValueError(
            "Use the original plan, local input and options or start a new output directory."
        )
    if not old:
        with db:
            db.execute("insert into config values(?)", (conf,))
        (root / "sources.json").write_text(json.dumps(PLAN, indent=2))
    blocked = []
    try:
        if args.local:
            for split in ["test", "dev", "train"]:
                k = "local_" + split
                ingest(db, root, k, k, localrows(args.local, split), 0)
        if args.coshe:
            process(db, root, {"coshe": 0}, args.threads)
        targets = {k: s["hours"] * H for k, s in PLAN.items() if s["hours"]}
        local = amount(db, "local_train")
        if local > 40 * H:
            raise ValueError("Local train cap is 40 hours.")
        targets["marathi"] -= local
        blocked = process(
            db, root, {k: v for k, v in targets.items() if v}, args.threads
        )
    finally:
        total = export(db, root)
    if blocked or total < 200 or any(amount(db, k) < v for k, v in targets.items()):
        raise SystemExit(
            "Incomplete. Check report.json and IndicVoices access. Re-run the same command."
        )
    print(
        "Candidate volume reached. Inspect source_shortfall_hours and review.jsonl before training."
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Paused. Run the same command to resume.")
