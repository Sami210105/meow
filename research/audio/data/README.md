# Build a 200-hour local ASR pool

Linux, Bash, Python 3.11–3.13. Unzip and open a terminal in the extracted directory. Find the SSD with lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS. Use your actual mount point in place of SSD. Choose a new output directory on that disk.

    bash run.sh "/run/media/$USER/SSD/asr200" --threads 4

The first run installs dependencies into a virtual environment on your computer. The output directory holds FLACs, partial downloads, manifests and SQLite progress. Estimate 12–15 GB of compressed training audio, plus temporary shards, dev data and filesystem overhead. Allow at least 25 GB free on ext4 with four workers. exFAT large allocation blocks and optional evaluation data can take substantially more. The number of network bytes can far exceed the final FLAC size.

Accept the dataset terms at https://huggingface.co/datasets/ai4bharat/IndicVoices and use a Hugging Face read token with access at https://huggingface.co/settings/tokens. The terminal prompt hides the token. It is sent only to Hugging Face for IndicVoices. Press Enter to build the public portion first, then repeat the command with access. The build exits incomplete if a required source falls short.

Ctrl+C pauses. Let active requests close before disconnecting. Rerun the same command to resume. You may change --threads between 1 and 8. The default is 4 concurrent downloads across sources and up to 4 audio decode/resample workers. Conversion and database writes are committed in deterministic order. Parallelism decreases when fewer sources remain. The script checks SHA256 after HTTP Range resume. A server returning a full file restarts that download. Interrupted conversion replays its shard, overwriting the same deterministic FLAC paths. Completed shards are skipped. Keep progress.sqlite and the audio folder together. Do not run multiple copies against the same output.

## Acquisition targets

All hours below count accepted train audio after the approximate 3% speaker holdout. Each source can overshoot by its last clip. Pinned file lists and revisions are in sources.json. The build does not substitute unrelated audio for missing hours.

- 60 h Hindi-English MUCS including monolingual segments, https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish-traintestblindsplit and https://openslr.org/104
- 40 h Hindi and 40 h Marathi from AI4Bharat IndicVoices. Avoid overlap with IndicVoices-R.
- 10 h each of Marathi SPRING-INX https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Marathi_R1 and https://huggingface.co/datasets/SPRINGLab/SPRING_INX_Marathi_R2
- 10 h general English https://huggingface.co/datasets/openslr/librispeech_asr
- 30 h Indian English lecture speech https://huggingface.co/datasets/skbose/indian-english-nptel-v0
- Optional --coshe downloads https://huggingface.co/datasets/soketlabs/CoSHE-Eval into eval only. This adds a separate noncommercial dataset, CC BY-NC 4.0. Check all upstream rights before use or redistribution. No IBM corpus included.

These are source quotas. No guaranteed amount of Marathi-English or trilingual switching. For up to 40 h of local training material, use --local /absolute/path/extra.jsonl on the first run. Local training reduces the Marathi IndicVoices quota one for one. Local dev/test are extra. Keep --local, --coshe and their input files consistent across restarts. Example line with a path relative to the manifest

    {"source":"personal","id":"001","speaker_id":"p01","split":"test","audio_filepath":"001.wav","text":"आज build पास झाला"}

## Review

Read report.json first. train/dev/test/eval.jsonl use relative paths under audio/. FLAC is 16 kHz mono PCM16. Original text preserved alongside NFC and whitespace normalization. No punctuation stripping, tokenizer or feature extraction. Training source clips outside 0.25–30 s, empty labels, silence, missing speakers, decode failures and duplicates go to review.jsonl by shard and row. Local and CoSHE durations are exempt. The builder keeps short speech and flags subsecond clips.

Local test and dev precede training. Hashes catch exact decoded duplicates only. Speaker groups are source-scoped, shared across SPRING releases and IndicVoices languages. SPRING prefixes are provisional. CoSHE lacks speaker IDs. Audit cross-source aliases, near duplicates, switch pairs and transcript quality before training.

After acquisition the runner verifies every FLAC and creates proxy-1to1-42.jsonl with 200 hours of scheduled exposure. This is a separate sampling experiment. It reuses file paths, can repeat clips and does not modify train.jsonl. Its JSON sidecar shows pool sizes, repeated passes and hours by source. A Latin plus Devanagari heuristic misses Hindi–Marathi and transliterated switches and can count loanwords as switches. Do not equate proxy ratios with confirmed switching. For a verified schedule, supply a CSV with header pcm_sha256,class and one training hash per line labeled cs, mono or skip. Strict mode ignores unlabelled examples.

    PY="${XDG_CACHE_HOME:-$HOME/.cache}/asr200-env/bin/python"
    OUT="/run/media/$USER/SSD/asr200"
    "$PY" build.py "$OUT" --report
    "$PY" mix.py "$OUT" --ratio 1:2 --seed 43
    "$PY" mix.py "$OUT" --strict --labels labels.csv --ratio 1:1
    "$PY" test_pipeline.py

The report command exports committed work when the builder is stopped. Tests cover interruption, rollback, deduplication, simulated Range resume and sampling ratios. Real Marathi and English samples passed threaded conversion and verification. The full 200-hour run and gated shards have not been tested here.
