from src.meow.audio.engines import AudioSink, AudioSource, STTStream, TTSStream, VADEngine
from src.meow.logger import configure_logging, get_logger
from pipeline import Pipeline

configure_logging()

logger = get_logger(__file__)

async def main() -> None:
    logger.info("Starting main function...")

    pipeline = Pipeline(
        PipelineConfig(),
        vad=VADEngine(),
        stt=STTStream(),
        tts=TTSStream(),
        slm=None,
        audio_in=AudioSource(),
        audio_out=AudioSink(),
        aec=AECProcessor(),
    )

    await pipeline.run()

    logger.info("Main function completed.")

if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
