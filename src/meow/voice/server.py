import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from meow.voice.pipeline import run
from pathlib import Path

INDEX_PATH = Path(__file__).parent / "index.html"

app = FastAPI()

@app.get("/")
async def index():
    return FileResponse(INDEX_PATH)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        await run(websocket)
    except Exception as e:
        print(f"Error in run: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
