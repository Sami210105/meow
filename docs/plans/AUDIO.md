# Build a model-independent, full-duplex voice pipeline

## 1. What this pipeline must do

One `Pipeline` instance owns one conversation. Microphone capture runs continuously, including while the assistant speaks. The assistant starts speaking as soon as the first usable response phrase has been synthesized. Confirmed user speech during assistant output interrupts generation, synthesis, queued audio, and current playback.

The core owns **ordering, turn decisions, cancellation, buffering, and metrics**. Adapters own devices, codecs, resampling, AEC implementation, VAD implementation, and model calls. This boundary lets you replace a backend without rewriting conversation logic.

```text
                         ┌──────── playback reference ────────┐
                         │                                      ↓
AudioSource → format check → AEC → VAD → TurnController     AudioSink
                              │           │                     ↑
                              │           ↓                     │
                              └→ STT → committed user text       │
                                          ↓                     │
                                    TextResponder               │
                                          ↓                     │
                                    TextSegmenter               │
                                          ↓                     │
                                         TTS → playback queue ───┘
```

Streaming overlap is essential: text generation continues while TTS synthesizes an earlier phrase and the sink plays an earlier audio chunk. [Salesforce voice agent tutorial](https://arxiv.org/pdf/2603.05413).

## 2. Contracts to define before orchestration

Define these in `models.py` and `engines.py`. Use plain dataclasses and `Protocol` interfaces; avoid a generic frame framework.

| Contract | Required fields or operations | Why it exists |
|---|---|---|
| `AudioFormat` | Sample rate, channel count, sample representation | Bytes have no meaning without format. Reject unsupported formats at adapter boundary. |
| `AudioFrame` | PCM bytes, format, sequence number, monotonic capture timestamp, duration | Preserve ordering and timing through AEC, VAD, and STT. |
| `PlaybackFrame` | PCM bytes, format, response ID, segment ID, sequence number | Identify and discard audio from an interrupted response. |
| `PlaybackProgress` | Response ID, segment ID, amount actually played, playback timestamp | Track audible output and provide AEC timing. “Sent to sink” is not “heard by user.” |
| `VadEvent` | Speech start/stop, event timestamp | VAD reports acoustic activity; turn controller decides its meaning. |
| `TranscriptEvent` | Partial/final, text, turn ID, sequence number | Partial text can change. Only a final event can commit a user turn. |
| `TextEvent` | Text delta or response complete, response ID | Let segmenter consume generation incrementally. |
| `PipelineEvent` | Event kind, turn/response ID, timestamp, error detail where relevant | Give UI and instrumentation a stable view of session behavior. |

Adapter protocols:

- `AudioSource`: open; yield frames continuously; close.
- `AudioSink`: accept playback frames; yield playback progress and playback-reference frames; `clear(response_id)` must stop both queued **and currently audible** output; drain; close.
- `EchoProcessor`: accept timestamped playback reference; process microphone frame; reset/close. A no-op adapter satisfies this interface when AEC is handled by transport.
- `VoiceActivityDetector`: process cleaned frame and return speech events; reset.
- `SpeechRecognizer`: open a stream for a turn; accept frames; yield partial/final transcript events; finish input; cancel/close.
- `TextResponder`: stream text for a committed user message and conversation context; cancel.
- `SpeechSynthesizer`: synthesize one text segment as audio frames; cancel.

Keep one canonical audio format **inside each stream**. Adapters perform any needed conversion before handing frames to core. Do not assume one rate works for capture, AEC, STT, TTS, and playback. AEC specifically needs near-end capture and far-end render streams, with timing that lets its adapter align them. [WebRTC audio processing API](https://chromium.googlesource.com/external/webrtc/+/master/api/audio/audio_processing.h).

**Checkpoint:** write fake adapters that satisfy every protocol. A source emits known frames; responder emits delayed text chunks; synthesizer emits tagged audio chunks; sink records what was played and supports immediate clear. No real device or model is needed to prove the contracts.

## 3. Implement input and turn handling

### 3.1 Capture and preprocessing

Run one capture task for the whole session. It validates frame order and format, pushes playback reference into AEC, then sends each cleaned microphone frame to VAD. Maintain a short, bounded **pre-roll ring** of cleaned frames so speech onset is not lost while VAD confirms a start.

Do not block capture behind slow STT or logging. Use bounded queues between capture and consumers. If input backlog exceeds its configured time budget, report an overload and reset the affected turn; silently dropping arbitrary PCM would produce misleading transcripts. Python’s `asyncio.Queue(maxsize=...)` supplies bounded backpressure, but capture needs an explicit overflow policy because real-time input cannot always wait. [Python queue documentation](https://docs.python.org/3/library/asyncio-queue.html).

### 3.2 Turn controller

The controller, not VAD or STT, owns the user-turn lifecycle:

1. In `LISTENING`, confirmed VAD speech creates a turn ID and STT stream. Replay pre-roll into STT, then feed live cleaned frames.
2. VAD silence starts an endpoint timer. New speech before expiry cancels that timer and continues the same turn.
3. At endpoint, tell STT input is complete. Wait for a final transcript until `transcript_final_timeout`.
4. Commit a nonempty final transcript exactly once. Empty final text emits `empty_turn` and returns to listening. Timeout emits `transcript_timeout`, cancels STT, and returns to listening.
5. Late STT events carrying an old turn ID are ignored.

A final transcript arriving early does not by itself close a turn if the user is still speaking. A pause alone does not start generation without final text. This separation follows current turn-management guidance: both endpoint decision and usable transcript matter. [Pipecat turn management](https://docs.pipecat.ai/api-reference/server/utilities/turn-management/user-turn-strategies).

**Checkpoint:** fake audio with a short internal pause yields one turn; two separated utterances yield two; delayed, empty, duplicate, and late final events have defined outcomes.

## 4. Implement streaming response and playback

Give every committed turn a new response ID. Start `TextResponder.stream(...)` immediately. A `TextSegmenter` buffers deltas and emits speech segments:

- Flush at a sentence boundary when text is available.
- If no sentence boundary arrives, flush a reasonable phrase at a configured size or time limit; never split inside a word.
- Flush remaining text at response completion.
- Preserve exact segment order and IDs.

A TTS worker consumes segments in order and streams `PlaybackFrame`s to a bounded playback queue. The sink starts playing as soon as the first frame arrives; it does **not** wait for the full response or full sentence audio. Text generation, segmentation, TTS, and playback run as separate supervised tasks, so each can progress while the next stage handles earlier output.

Track two versions of assistant text: **generated** and **confirmed spoken**. Advance confirmed spoken text from sink playback progress. On interruption, conversation context records completed spoken segments and marks the response interrupted; it must not claim the entire generated answer was delivered. For an audio chunk stopped mid-segment, retain an interruption marker rather than guessing which words were heard.

**Checkpoint:** a fake responder emits three delayed phrases. Sink starts playing phrase one while phrase three has not yet been generated. Playback order stays stable even when TTS emits uneven chunk sizes.

## 5. Implement barge-in as a priority control path

Barge-in starts from **AEC-cleaned** microphone audio while response generation or playback is active. VAD raises a candidate interruption. The controller confirms it using a configurable minimum speech duration and a short cooldown after playback begins. Do not require a final STT transcript to stop playback; that would make interruption feel late. Continue collecting input and pre-roll during confirmation.

On confirmation, perform this sequence as one controller operation:

1. Allocate the new user turn ID and invalidate the active response ID.
2. Command sink to stop audible output and clear queued frames for the old response.
3. Cancel responder and TTS work for the old response.
4. Start or continue STT for the new user turn, including its pre-roll.
5. Reject all later text, TTS, and playback frames bearing the invalid response ID.

Cancellation is cooperative: backend tasks may still yield after cancellation. Response IDs provide the final guard. The sink’s immediate stop capability is a **required adapter contract**; clearing only an `asyncio.Queue` cannot stop audio already buffered in a device or transport.

Track false-interruption cases separately: brief sounds below confirmation threshold return to speaking; confirmed speech with no final words still counts as an interruption, but yields an empty user turn. Do not automatically replay partially heard assistant audio.

**Checkpoint:** trigger user speech while text is generating, while TTS is running, and while the sink has queued audio. In all three cases, audible output stops, a new turn is recognized, and old output never reappears. LiveKit documents the practical distinction between VAD activity, actual interruptions, and false interruptions. [LiveKit interruption handling](https://docs.livekit.io/agents/logic/turns/adaptive-interruption-handling/).

## 6. Own concurrency, lifecycle, and errors

Use one supervisor in `pipeline.py` to create and await capture, playback-reference, STT, responder, TTS, and playback tasks. Keep queues private to the pipeline. Each turn and response owns its cancellable child tasks.

Define state as `LISTENING`, `USER_TURN`, `RESPONDING`, `SPEAKING`, `STOPPING`, `STOPPED`. `RESPONDING` and `SPEAKING` describe the response path; capture remains active in both. Use IDs, rather than state alone, to decide whether an asynchronous event is current.

- `start()`: validate compatible adapter formats and config, open adapters, then launch tasks.
- `stop(graceful=True)`: stop accepting new turns, let current output drain, then close adapters.
- `stop(graceful=False)`: invalidate active IDs, clear sink, cancel tasks, then close adapters.
- Unexpected capture or sink failure ends the session and cleans up everything.
- STT failure aborts that user turn with an event. Responder or TTS failure aborts that response, clears its output, and returns to listening.
- Cleanup runs once even when cancellation happens during startup or playback.

**Checkpoint:** inject a failure at each adapter and at each lifecycle phase. No task remains running; sink contains no stale response audio; one clear error event identifies the failed stage.

## 7. Config, measurement, and acceptance

Put orchestration policy in one validated `PipelineConfig` in `config.py`. Group knobs by what they affect:

| Group | Knobs | Measure before changing |
|---|---|---|
| Capture | Frame duration, pre-roll duration, input queue time budget | Missing speech onset, input backlog |
| Turn end | Speech-start confirmation, endpoint silence, STT final timeout | False turns, clipped utterances, speech-end-to-final delay |
| Barge-in | Confirmation duration, playback-start cooldown | False interruptions, user-speech-to-playback-stop delay |
| Response | Segment size, segment flush delay, pending TTS segments | First audio delay, unnatural phrase breaks |
| Playback | Maximum buffered audio duration | Playback lag, audio discarded on interruption |

Use time budgets rather than arbitrary queue item counts where frame sizes can differ. Make config immutable for a session; a later tuning change applies to new sessions. Keep model-specific thresholds and hardware calibration in adapters.

Emit one timeline per turn: first speech, last speech, endpoint decision, final transcript, first response text, first TTS audio, first audible playback, response end or interruption. Also emit queue occupancy, overflow count, and cancellation reason. Report p50/p95/p99 across turns during later evaluation; never tune from one clip. [Pipecat latency observer](https://docs.pipecat.ai/api-reference/server/utilities/observers/user-bot-latency-observer).

**Final acceptance:** run deterministic fake-adapter scenarios covering normal conversation, pauses, overlapping streaming stages, empty/delayed transcripts, barge-in at every response stage, echo-only input, false interruption, stale output after cancel, slow consumers, failures, and both stop modes. Only then connect real backends and calibrate AEC alignment, VAD thresholds, and latency knobs on the intended transport.

## Repository order

Implement contracts first in `models.py` and `engines.py`; policy in `config.py`; turn, response, and session coordination in `pipeline.py`; composition only in `main.py`. Replace the existing incomplete scaffolding as each layer becomes usable. Keep backend trials and benchmarks under `research/audio/`.

Assumptions: one active user turn and one active assistant response per session; full-duplex input; streaming text responder; immediate barge-in after confirmation. Skipped: backend selection and numeric tuning defaults. Main risk: a real sink may buffer audio beyond core’s visibility, so its interrupt and playback-progress adapter must be validated on the chosen transport.
