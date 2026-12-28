from pathlib import Path

class AudioConfig(BaseSettings):
    sample_rate: int = 16_000

    # barge-in
    barge_in_min_speech_ms: int = 400
    barge_in_min_words: int = 2
    barge_in_cooldown_ms: int = 200

    # endpointing
    endpoint_silence_ms: int = 500

    # SLM
    system_prompt_path: Path = Path(__file__).parent.parent / "prompts/system_prompt.md"
    stop_words: frozenset[str] = Field(
        default_factory=lambda: frozenset(
            {"stop", "wait", "no", "cancel", "abort", "exit", "kill", "enough"}
        )
    )

    model_config = SettingsConfigDict(
        env_file: ".env",
        extra="ignore",
        populate_by_name=True,
        env_prefix="AUDIO_",
    )

    def set(self key: str, value: Any) -> None:
        setattr(self, key, value)

config = AudioConfig()
