import asyncio
from typing import Optional

from src.meow.audio.engines import AudioSink, AudioSource, STTStream, TTSStream, VADEngine
from src.meow.audio.models import State
from src.meow.logger import get_logger

logger = get_logger(__file__)

class Pipeline:
    def __init__(self):
        ...

    def __init__(
        self,
        config: PipelineConfig,
        vad: VADEngine,
        stt: STTStream,
        tts: TTSStream,
        slm: Optional[SLMEngine],
        audio_in: AudioSource,
        audio_out: AudioSink,
        aec: AECProcessor
    ):
        self.config = config
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.slm = slm
        self.audio_in = audio_in
        self.audio_out = audio_out
        self.aec = aec

        self._ref_buffer = bytearray()
        self._stop = asyncio.Event()

        self.state = State.IDLE

    def _update_state(self, new_state: State) -> None:
        self.state = new_state
        logger.info(f"Pipeline running, state={self.state}")

    async def run(self) -> None:
        self._update_state(State.LISTENING)

        try:
            async for chunk in self.audio_in.chunks():
                if self._stop.is_set():
                    break

                if self.aec is not None:
                    cleaned = await self.aec.process(chunk, bytes(self._ref_buffer))
                else:
                    cleaned = chunk

                is_speech = await self.vad.is_speech(cleaned)

                if self.state == State.LISTENING:
                    await self.stt.feed(cleaned)

                    if is_speech:
                        ...

        except Exception:
            ...
