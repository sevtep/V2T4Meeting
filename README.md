# Voice2Text4Meeting

A desktop GUI for transcribing meeting recordings to text, powered by [WhisperX](https://github.com/m-bain/whisperX).

**Author:** Jacob Zhu, 2026

## Features

- GPU-accelerated transcription (NVIDIA CUDA)
- Automatic language detection (English, Chinese, and more)
- Word-level timestamp alignment
- Speaker diarization (identify who said what)
- Multiple output formats: TXT, SRT subtitles, JSON
- Local model caching — download once, use offline
- Real-time progress display

## Requirements

- Windows 10/11
- Python 3.11 (via Anaconda recommended)
- NVIDIA GPU with 4+ GB VRAM (CPU mode also supported)
- FFmpeg

## Quick Start

### 1. Install (one-time)

Double-click `install.bat`, or run manually:

```bash
conda create -n whisperx python=3.11 -y
conda activate whisperx
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install whisperx customtkinter pyinstaller
winget install ffmpeg
```

### 2. Build launcher exe

```bash
conda activate whisperx
python build.py
```

This creates `dist/Voice2Text4Meeting.exe` (~5 MB). Copy it to the project folder.

### 3. Run

Double-click `Voice2Text4Meeting.exe`, or:

```bash
conda activate whisperx
python gui.py
```

### 4. (Optional) Speaker Diarization

To identify different speakers in a recording:

1. Create a free account at [huggingface.co](https://huggingface.co)
2. Generate an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Accept the model agreements:
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
4. Enter the token in the app **Settings**, or set `HF_TOKEN` environment variable

## Usage

1. Click **Browse** to select an audio/video file
2. Choose output folder
3. Select model (large-v2 recommended for best quality)
4. Click **Start**

Click **Env** to check if all dependencies are properly installed.

## Models

| Model | VRAM | Quality | Speed |
|-------|------|---------|-------|
| large-v2 | ~6 GB | Best | ~9x realtime |
| medium | ~4 GB | Good | ~15x realtime |
| small | ~2 GB | OK | ~25x realtime |
| base | ~1 GB | Basic | ~40x realtime |
| tiny | ~1 GB | Draft | ~60x realtime |

Models are downloaded automatically on first use and cached in the `models/` folder.

## Supported Formats

**Input:** mp3, mp4, wav, m4a, ogg, flac, mkv, avi, aac, wma, webm

**Output:**
- `.txt` — Plain text transcript
- `.srt` — Subtitles with timestamps
- `.json` — Full data with word-level timestamps

## Project Structure

```
V2T4Meeting/
├── gui.py              ← Main GUI application
├── launcher.py         ← Lightweight exe launcher
├── build.py            ← Build script (creates exe)
├── transcribe.py       ← CLI version
├── install.bat         ← One-time environment setup
├── models/             ← Auto-downloaded, git-ignored
├── output/             ← Transcription results, git-ignored
└── settings.json       ← User settings, git-ignored
```

## License

MIT License - see [LICENSE](LICENSE) for details.
