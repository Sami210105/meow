use std::fs;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};
use tinyasr::{Event, Files, Models, Options, Word};

#[allow(clippy::chunks_exact_to_as_chunks)]
fn wav_samples(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    if bytes.get(0..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WAVE") {
        return Err("expected RIFF/WAVE input".into());
    }
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut data = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let start = at + 8;
        let end = start
            .checked_add(len)
            .filter(|&x| x <= bytes.len())
            .ok_or("bad WAV chunk")?;
        if id == b"fmt " && len >= 16 {
            format = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
            channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
            rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
            bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
        } else if id == b"data" {
            data = Some(&bytes[start..end]);
        }
        at = end + (len & 1);
    }
    if (format, channels, rate, bits) != (1, 1, 16000, 16) {
        return Err(format!("expected mono 16 kHz PCM16; got format={format} channels={channels} rate={rate} bits={bits}"));
    }
    let data = data.ok_or("WAV has no data chunk")?;
    Ok(data
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect())
}

fn render(words: &[Word]) -> String {
    let mut out = String::new();
    for word in words {
        if !out.is_empty() && !word.join {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

fn transcribe(
    models: &Models,
    chunk_ms: usize,
    path: &str,
    languages: &[&str],
    paced: bool,
) -> Result<(Option<f64>, f64, f64, String), String> {
    let audio = wav_samples(path)?;
    let started = Instant::now();
    let mut deadline = started;
    let mut first_ms = None;
    let mut decode_ms = 0.0;
    let mut committed = Vec::new();
    let mut partial = Vec::new();
    let mut session = tinyasr::Session::new(models, languages, Options::default());
    for samples in audio.chunks(chunk_ms.max(1) * 16) {
        if paced {
            deadline += Duration::from_secs_f64(samples.len() as f64 / 16_000.0);
            if let Some(wait) = deadline.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        let before = Instant::now();
        let events = session.push(samples);
        decode_ms += before.elapsed().as_secs_f64() * 1000.0;
        for event in events {
            match event {
                Event::Commit(words) => committed.extend(words),
                Event::Replace(words) => committed = words,
                Event::Partial { open, tail } => {
                    partial = open;
                    partial.extend(tail);
                }
                _ => continue,
            }
            if first_ms.is_none() && (!committed.is_empty() || !partial.is_empty()) {
                first_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    let flush_started = Instant::now();
    for event in session.finish() {
        match event {
            Event::Commit(words) => committed.extend(words),
            Event::Replace(words) => committed = words,
            Event::Partial { open, tail } => {
                partial = open;
                partial.extend(tail);
            }
            _ => continue,
        }
        if first_ms.is_none() && (!committed.is_empty() || !partial.is_empty()) {
            first_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let flush_ms = flush_started.elapsed().as_secs_f64() * 1000.0;
    committed.extend(partial);
    Ok((first_ms, decode_ms, flush_ms, render(&committed)))
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let asr_path = args
        .next()
        .ok_or("usage: tinyasr_runner MODEL.tzf VAD.onnx THREADS")?;
    let vad_path = args
        .next()
        .ok_or("usage: tinyasr_runner MODEL.tzf VAD.onnx THREADS")?;
    let threads = args
        .next()
        .ok_or("usage: tinyasr_runner MODEL.tzf VAD.onnx THREADS")?
        .parse()
        .map_err(|_| "invalid thread count")?;
    let language = args.next().unwrap_or_else(|| "hi,mr".into());
    let languages: Vec<&str> = language.split(',').collect();
    let paced = args.next().as_deref() == Some("paced");
    let asr = fs::read(asr_path).map_err(|e| e.to_string())?;
    let vad = fs::read(vad_path).map_err(|e| e.to_string())?;
    let mut models = Models::load(Files {
        asr: &asr,
        vad: &vad,
    })
    .map_err(str::to_owned)?;
    models.set_threads(threads);
    let chunk_ms = models.chunk_ms() as usize;
    println!("READY\t{chunk_ms}");
    io::stdout().flush().map_err(|e| e.to_string())?;
    for line in io::stdin().lock().lines() {
        let path = line.map_err(|e| e.to_string())?;
        if path.is_empty() {
            continue;
        }
        match transcribe(&models, chunk_ms, &path, &languages, paced) {
            Ok((ttfo, decode_ms, flush_ms, text)) => println!(
                "{}\t{decode_ms:.3}\t{flush_ms:.3}\t{}",
                ttfo.map(|x| format!("{x:.3}")).unwrap_or_default(),
                text.replace(['\n', '\r', '\t'], " ")
            ),
            Err(error) => println!("ERROR\t{}", error.replace(['\n', '\r', '\t'], " ")),
        }
    }
    Ok(())
}
