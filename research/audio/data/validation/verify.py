import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

root = Path(sys.argv[1])
seen = set()
for split in ["test", "dev", "eval", "train"]:
    p = root / (split + ".jsonl")
    if not p.exists():
        continue
    rows = 0
    for r in map(json.loads, p.open()):
        x, sr = sf.read(root / r["audio_filepath"], dtype="int16")
        assert sr == 16000 and x.ndim == 1 and len(x) / sr == r["duration"]
        h = hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()
        assert h == r["pcm_sha256"] and h not in seen
        assert r["text"] and r["split"] == split
        seen.add(h)
        rows += 1
    print(split, rows)
assert seen
