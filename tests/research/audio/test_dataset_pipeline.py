import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from research.audio.data.acquisition import build
from research.audio.data.preprocessing import mix


class Test(unittest.TestCase):
    def test_range(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.part"
            p.write_bytes(b"abc")
            with (
                patch("research.audio.data.acquisition.build.requests.head") as h,
                patch("research.audio.data.acquisition.build.requests.get") as g,
            ):
                h.return_value.headers = {
                    "x-linked-size": "6",
                    "x-linked-etag": hashlib.sha256(b"abcdef").hexdigest(),
                }
                res = g.return_value.__enter__.return_value
                res.status_code = 206
                res.headers = {"content-range": "bytes 3-5/6"}
                res.iter_content.return_value = [b"def"]
                build.download(build.PLAN["english"], "file", p)
                assert g.call_args.kwargs["headers"]["Range"] == "bytes=3-"
                assert p.read_bytes() == b"abcdef"

    def test_interrupt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            db = build.setup(root)

            def row(i):
                b = io.BytesIO()
                sf.write(b, np.sin(np.arange(8000) * i / 20) * 0.3, 8000, format="WAV")
                return {
                    "text": "आज build" if i == 1 else "आज",
                    "speaker_id": "A",
                    "source": "local",
                    "split": "train",
                }, b.getvalue()

            def bad():
                yield row(1)
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                build.ingest(db, root, "local_train", "job", bad(), 0)
            assert build.amount(db, "local_train") == 0
            for _ in range(2):
                build.ingest(
                    db, root, "local_train", "job", [row(1), row(2), row(1)], 0
                )
            assert build.amount(db, "local_train") == 32000
            build.export(db, root)
            for ratio in ["1:1", "2:3", "1:2"]:
                s = mix.mix(root, 30 / 3600, ratio, 42)
                assert (
                    abs(
                        s["cs"]["scheduled_hours"] / s["mono"]["scheduled_hours"]
                        - int(ratio[0]) / int(ratio[-1])
                    )
                    < 0.01
                )
            db.close()


if __name__ == "__main__":
    unittest.main()
