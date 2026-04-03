"""
Voice to Text using WhisperX
Usage:
    python transcribe.py audio.mp3
    python transcribe.py audio.mp3 --language zh --model large-v2
    python transcribe.py audio.mp3 --diarize --hf_token YOUR_TOKEN
    python transcribe.py audio.mp3 --device cpu  # fallback to CPU
"""

import argparse
import json
import os
import sys
import time

# Prepend winget ffmpeg (8.x) to PATH to avoid conda DLL conflicts on Windows
_WINGET_FFMPEG = r"C:\Users\zczsp\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1-full_build\bin"
if os.path.isdir(_WINGET_FFMPEG):
    os.environ["PATH"] = _WINGET_FFMPEG + os.pathsep + os.environ.get("PATH", "")

import torch
import whisperx


def _step(n, total, label):
    print(f"\n[{n}/{total}] {label}", flush=True)


def _bar(current, total, width=40):
    pct = current / total if total else 0
    filled = int(width * pct)
    bar = "█" * filled + "░" * (width - filled)
    return f"  [{bar}] {pct*100:.1f}%  ({current:.0f}s / {total:.0f}s)"


def transcribe(
    audio_path: str,
    model_name: str = "large-v2",
    language: str = None,
    device: str = "cuda",
    compute_type: str = "float16",
    batch_size: int = 16,
    hf_token: str = None,
    diarize: bool = False,
    output_dir: str = "output",
):
    t0 = time.time()
    total_steps = 5 if diarize else 4

    print(f"\n{'='*55}")
    print(f"  WhisperX Voice-to-Text")
    print(f"  Device : {device}  |  Model: {model_name}  |  Precision: {compute_type}")
    if device == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory // 1024**2
        print(f"  GPU    : {torch.cuda.get_device_name(0)}  ({vram} MB)")
    print(f"  Audio  : {os.path.basename(audio_path)}")
    print(f"{'='*55}")

    # Step 1 — load model
    _step(1, total_steps, "Loading Whisper model (first run downloads ~3 GB)...")
    t1 = time.time()
    model = whisperx.load_model(model_name, device, compute_type=compute_type)
    print(f"  Done in {time.time()-t1:.1f}s", flush=True)

    # Step 2 — load audio & get duration
    _step(2, total_steps, "Loading audio...")
    t2 = time.time()
    audio = whisperx.load_audio(audio_path)
    duration = len(audio) / 16000  # whisperx loads at 16kHz
    m, s = divmod(int(duration), 60)
    print(f"  Duration: {m}m {s}s  |  Loaded in {time.time()-t2:.1f}s", flush=True)

    # Step 3 — transcribe
    _step(3, total_steps, f"Transcribing (~{max(1, int(duration/25))}–{max(1, int(duration/15))} min estimated)...")
    t3 = time.time()

    # Monkey-patch to show live segment progress
    _seg_count = [0]
    _orig_transcribe = model.transcribe

    def _patched_transcribe(audio, **kwargs):
        result = _orig_transcribe(audio, **kwargs)
        _seg_count[0] = len(result.get("segments", []))
        return result

    model.transcribe = _patched_transcribe
    result = model.transcribe(audio, batch_size=batch_size, language=language)

    elapsed = time.time() - t3
    detected_lang = result.get("language", "unknown")
    segs = len(result["segments"])
    speed = duration / elapsed if elapsed > 0 else 0
    print(f"  Language : {detected_lang}")
    print(f"  Segments : {segs}")
    print(f"  Speed    : {speed:.1f}x realtime  ({elapsed:.1f}s elapsed)")
    print(_bar(duration, duration))

    # Step 4 — align timestamps
    _step(4, total_steps, "Aligning word-level timestamps...")
    t4 = time.time()
    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=detected_lang, device=device
        )
        result = whisperx.align(
            result["segments"], model_a, metadata, audio, device,
            return_char_alignments=False,
        )
        print(f"  Done in {time.time()-t4:.1f}s", flush=True)
    except Exception as e:
        print(f"  Skipped: {e}", flush=True)

    # Step 5 — diarize (optional)
    if diarize:
        _step(5, total_steps, "Identifying speakers...")
        if not hf_token:
            print("  Skipped: --hf_token required", flush=True)
        else:
            t5 = time.time()
            from whisperx.diarize import DiarizationPipeline
            diarize_model = DiarizationPipeline(token=hf_token, device=device)
            diarize_segments = diarize_model(audio)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            print(f"  Done in {time.time()-t5:.1f}s", flush=True)

    # Save outputs
    base_name = os.path.splitext(os.path.basename(audio_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    txt_path = os.path.join(output_dir, f"{base_name}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in result["segments"]:
            speaker = f"[{seg['speaker']}] " if "speaker" in seg else ""
            f.write(f"{speaker}{seg['text'].strip()}\n")

    json_path = os.path.join(output_dir, f"{base_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    srt_path = os.path.join(output_dir, f"{base_name}.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result["segments"], 1):
            start = _fmt_time(seg["start"])
            end = _fmt_time(seg["end"])
            speaker = f"[{seg['speaker']}] " if "speaker" in seg else ""
            f.write(f"{i}\n{start} --> {end}\n{speaker}{seg['text'].strip()}\n\n")

    total_time = time.time() - t0
    print(f"\n{'='*55}")
    print(f"  Finished in {total_time:.0f}s  ({total_time/60:.1f} min)")
    print(f"  Output → {os.path.abspath(output_dir)}/")
    print(f"    {base_name}.txt   — plain transcript")
    print(f"    {base_name}.srt   — subtitles")
    print(f"    {base_name}.json  — full data with timestamps")
    print(f"{'='*55}\n")
    return result


def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def main():
    parser = argparse.ArgumentParser(description="WhisperX Voice-to-Text (GPU optimized)")
    parser.add_argument("audio", help="Path to audio/video file (mp3, mp4, wav, m4a, etc.)")
    parser.add_argument(
        "--model", default="large-v2",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Model size (default: large-v2)"
    )
    parser.add_argument("--language", default=None,
                        help="Force language: 'en' or 'zh'. Auto-detects if omitted.")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--compute_type", default="float16",
                        choices=["int8", "float16", "float32"],
                        help="Precision (default: float16 for GPU)")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size (default: 16; lower if out-of-memory)")
    parser.add_argument("--diarize", action="store_true",
                        help="Identify different speakers")
    parser.add_argument("--hf_token", default=None,
                        help="HuggingFace token (required for --diarize)")
    parser.add_argument("--output_dir", default="output")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        print(f"Error: File not found: {args.audio}")
        sys.exit(1)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU.")
        args.device = "cpu"
        args.compute_type = "int8"

    transcribe(
        audio_path=args.audio,
        model_name=args.model,
        language=args.language,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        hf_token=args.hf_token,
        diarize=args.diarize,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
