import asyncio
from typing import AsyncIterator

from src.meow.audio.types import STTPartial, STTResult

class AudioSource:
    def __init__(self, name: str):
        self.name = name

    async def chunks(self) -> AsyncIterator[bytes]:
        """An async generator that yields chunks of audio data."""
        ...

    async def close(self) -> None:
        """Close the audio source and release any resources."""
        ...

class AudioSink:
    def __init__(self, name: str):
        self.name = name

    async def write(self, pcm: bytes) -> None:
        """Write PCM audio data to the sink."""
        ...

    async def flush(self) -> None:
        """Flush any buffered audio data to the sink."""
        ...

    async def close(self) -> None:
        """Close the audio sink and release any resources."""
        ...

class VADEngine:
    """Acoustic VAD on 16kHz PCM audio."""

    def is_speech(self, pcm: bytes) -> bool:
        """Determine if the given PCM audio chunk contains speech."""
        ...

class STTStream:
    """Streaming ASR interface for continuous speech recognition."""

    def __init__(self):
        ...

    async def feed(self, pcm: bytes) -> None:
        ...

    async def partials(self) -> AsyncIterator[STTPartial]:
        ...

    async def finalize(self) -> STTResult:
        ...

    async def cancel(self) -> None:
        ...

class TTSStream:
    """Streaming TTS interface for continous speech synthesis."""

    async def synthesize(self, text: str, cancel: asyncio.Event) -> AsyncIterator[bytes]:
        """Synthesize speech from text and yield PCM audio chunks."""
        ...

    async def cancel(self) -> None:
        ...
