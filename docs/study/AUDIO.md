Read **your installed Pipecat 1.13.0 source** alongside a small number of explanations. Online examples and docs can describe a newer release; the files under `.venv` are the code your project will actually run.

Use this order. At each step, produce the short artifact listed before moving on. You do not need to read whole 1,000-line files.

## 1. See one complete conversation first

Read [Salesforce’s voice-agent paper](https://arxiv.org/pdf/2603.05413), specifically its cascaded pipeline, streaming, and latency sections. Then read this [Pipecat voice example](https://github.com/pipecat-ai/pipecat/blob/main/examples/voice/voice-xai.py) only from service construction through the `Pipeline([...])` list.

**Look for:** Where does audio enter? Which object decides the user turn ended? Where does text become audio? Which object owns running the pipeline?

**Write:** A one-page sequence diagram for one turn. Label stages that overlap. Do not copy the example yet.

## 2. Learn Pipecat’s unit of communication: frames

Read [Pipeline & Frame Processing](https://docs.pipecat.ai/pipecat/learn/pipeline), stopping after **Frame Processing Order**. Then inspect these portions of your installed [frames.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/frames/frames.py:122):

- `SystemFrame`, `DataFrame`, `ControlFrame`
- `InputAudioRawFrame`, `TranscriptionFrame`, `LLMTextFrame`, `TTSAudioRawFrame`
- `InterruptionFrame`, `StartFrame`, `CancelFrame`, `EndFrame`

**Understand:** A frame is both data and a scheduling choice. Audio input and interruption have different urgency from ordered output audio. `EndFrame` and `CancelFrame` mean different things.

**Write:** A table of those frames: producer, consumer, direction, priority, and whether interruption should discard them. This prevents “everything is an audio/text event” from becoming your mental model.

## 3. Learn how a processor runs

Read the `process_frame`, `push_frame`, and interruption handling methods in [frame_processor.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/processors/frame_processor.py:840). Read the [custom processor guide](https://docs.pipecat.ai/pipecat/fundamentals/custom-frame-processor) after you have inspected those methods.

**Understand:** A processor receives frames, may start asynchronous work, and forwards frames. Its queue and lifecycle matter as much as its transformation. Follow one frame downstream and one interruption through the source.

**Write:** A tiny processor that observes frame types and timestamps without changing them. Run it between two stages. Check that ordinary output continues to pass through. This is your first safe instrumentation point.

## 4. Learn who owns startup, shutdown, and failures

Read the short [pipeline.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/pipeline/pipeline.py:91) first. Then read only `stop_when_done`, `cancel`, and `run` in [worker.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/pipeline/worker.py:793).

**Understand:** `Pipeline` connects processors; `PipelineWorker` owns execution. Map graceful completion versus immediate cancellation. Ask what happens to queued frames and running service tasks in each case.

**Write:** A lifecycle diagram: construct → setup → run → graceful end / interruption / fatal error → cleanup. This is the part you would otherwise have to reproduce in your own orchestrator.

## 5. Trace microphone audio into a user turn

Read [Speech Input & Turn Detection](https://docs.pipecat.ai/pipecat/learn/speech-input). Then follow the installed [input transport](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/transports/base_input.py:271), [user aggregator](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/processors/aggregators/llm_response_universal.py:612), and [turn controller](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/turns/user_turn_controller.py:200).

**Understand:** VAD reports speech activity; STT reports words; turn strategies decide when to respond. In the turn controller, focus on `_handle_transcription`, `_trigger_user_turn_start`, and `_trigger_user_turn_stop`. Do not confuse VAD silence with end of thought.

**Write:** For three recordings—short pause, long pause, and speech with empty STT—predict the sequence of VAD, transcript, and turn events. Then capture actual events and compare.

## 6. Study one tunable turn strategy in full

Read [speech_timeout_user_turn_stop_strategy.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/turns/user_stop/speech_timeout_user_turn_stop_strategy.py:27). It is small enough to follow end to end. Read the relevant part of [turn-strategy guidance](https://docs.pipecat.ai/api-reference/server/utilities/turn-management/user-turn-strategies).

**Understand:** Which event starts the timer? Does it wait for transcription? What resets it? What is a safety timeout versus an ordinary endpoint delay?

**Experiment:** Run the same pause corpus with two settings. Record false early endpoints, late responses, and speech-end-to-turn-decision latency. This teaches tuning through evidence, not intuition.

## 7. Follow generated text into audible output

Read [Text to Speech](https://docs.pipecat.ai/pipecat/learn/text-to-speech), especially its text aggregation behavior. Inspect the installed [TTS service base](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/services/tts_service.py:117), [assistant aggregator](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/processors/aggregators/llm_response_universal.py:1616), and [output transport](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/transports/base_output.py:358).

**Understand:** When are streaming text fragments grouped for speech? When is audio generated versus queued versus played? Which text enters conversation history if playback is interrupted?

**Write:** A timeline for three phrases showing first generated text, first TTS audio, and first output audio. Test a slow TTS and a slow output transport separately.

## 8. Trace barge-in all the way to the speaker

Return to `_start_interruption` in [frame_processor.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/processors/frame_processor.py:1152), then follow `InterruptionFrame` handling in [base_output.py](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/transports/base_output.py:379). Compare with [Hugging Face speech-to-speech](https://github.com/huggingface/speech-to-speech), whose README distinguishes cancelling server response work from dropping client-queued audio.

**Understand:** Interruption has several effects: stop generation, prevent late frames from playing, discard queued audio, and stop the transport’s current playback. Trace each separately. A server cancellation timestamp is not proof that the speaker became silent then.

**Experiment:** Interrupt at three points: text generating, TTS generating, and audio already buffered. Measure user-speech-to-audible-silence. Listen for stale audio after the next turn begins.

## 9. Study AEC at the transport boundary

Read the near-end and far-end stream descriptions in the [WebRTC Audio Processing Module interface](https://chromium.googlesource.com/external/webrtc/+/master/api/audio/audio_processing.h). Then read [Pipecat’s transport choice explanation](https://docs.pipecat.ai/client/concepts/choosing-a-transport).

**Understand:** AEC needs microphone audio and a playback reference with suitable timing. Browser WebRTC can do this at the client. A server that only receives already processed audio cannot reconstruct exact speaker timing. For local audio, the device path may differ.

**Write:** For the transport you intend to use, identify where capture, actual speaker playback, AEC, and VAD occur. Do this before adding an `AECProcessor` class to Meow.

## 10. Learn to measure the full turn

Read the [User-Bot Latency Observer explanation](https://docs.pipecat.ai/api-reference/server/utilities/observers/user-bot-latency-observer), then inspect its installed [implementation](/home/ojas/projects/meow/.venv/lib/python3.13/site-packages/pipecat/observers/user_bot_latency_observer.py:509).

**Understand:** Which timestamps come from VAD, service metrics, and output? Which gaps are unaccounted for? One “total latency” number cannot tell you which stage to optimize.

**Write:** A per-turn report with endpoint wait, STT wait, first text, TTS first audio, first playback, and barge-in stop time. Run multiple clips; compare p50 and p95 rather than optimizing one recording.

### Reading rule

For each source file, answer four questions before continuing: **What does it own? What input changes its state? What can it emit? What happens on cancellation?** If you cannot answer one, follow only that call path. Avoid reading the entire repository sequentially.

**Start today with steps 1–3.** Steps 5–8 are the core of turn-taking and barge-in. Steps 9–10 become important once you choose a transport and start tuning.

Skipped: executing examples or changing Meow. Online Pipecat pages may advance beyond your installed 1.13.0; use linked local source to verify exact behavior.
