import argparse
import wave

import sounddevice as sd


def record_wav(out_path: str, seconds: float, sample_rate: int = 16000) -> None:
    frames = int(seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_path")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--rate", type=int, default=16000)
    args = p.parse_args()
    record_wav(args.out_path, args.seconds, args.rate)


if __name__ == "__main__":
    main()
