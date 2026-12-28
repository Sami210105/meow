from enum import Enum
import time
from typing import Optional

from pydantic import BaseModel

class STTPartial(BaseModel):
    text: str
    is_final: bool
    timestamp: float = Field(default_factory=time.monotonic)

class STTResult(BaseModel):
    text: str
    language: Optional[str] = None

class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
