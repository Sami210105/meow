"""Local recorder UI and fixed personal dataset storage endpoint."""

from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[4]
EVAL_DIR = ROOT / "artifacts" / "audio" / "datasets" / "personal-en"
PAGE = Path(__file__).with_name("record.html")
BUCKETS = {"nat", "pau", "code", "task", "tail"}

app = FastAPI()


class Clip(BaseModel):
    stem: str
    reference: str
    recorded: bool


def clip_path(stem: str, suffix: str) -> Path:
    if not stem or Path(stem).name != stem or stem.split("_", 1)[0] not in BUCKETS:
        raise HTTPException(400, "Invalid clip name")
    return EVAL_DIR / f"{stem}{suffix}"


@app.get("/")
@app.get("/research/audio/tools/recorder/record.html")
def index():
    return FileResponse(PAGE)


@app.get("/api/clips", response_model=list[Clip])
def clips():
    result = []
    for reference in sorted(EVAL_DIR.glob("*_ground_truth.txt")):
        stem = reference.name.removesuffix("_ground_truth.txt")
        if stem.split("_", 1)[0] not in BUCKETS:
            continue
        result.append(
            Clip(
                stem=stem,
                reference=reference.read_text(encoding="utf-8").strip(),
                recorded=clip_path(stem, ".wav").is_file(),
            )
        )
    return result


@app.get("/api/clips/{stem}.wav")
def recording(stem: str):
    path = clip_path(stem, ".wav")
    if not path.is_file():
        raise HTTPException(404, "Recording not found")
    return FileResponse(path, media_type="audio/wav")


@app.put("/api/clips/{stem}.wav")
async def save_recording(stem: str, audio: bytes = Body()):
    path = clip_path(stem, ".wav")
    if not audio.startswith(b"RIFF") or audio[8:12] != b"WAVE":
        raise HTTPException(415, "Expected a WAV recording")
    if not clip_path(stem, "_ground_truth.txt").is_file():
        raise HTTPException(404, "Ground truth not found")
    path.write_bytes(audio)
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "research.audio.tools.recorder.server:app",
        host="127.0.0.1",
        port=8765,
        reload=False,
    )
