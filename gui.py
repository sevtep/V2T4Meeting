"""
Voice2Text4Meeting — WhisperX GUI
"""

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

# ── Paths ─────────────────────────────────────────────────────────────────────
if getattr(sys, "frozen", False):
    PROJECT_DIR = Path(sys.executable).parent
else:
    PROJECT_DIR = Path(__file__).parent

MODELS_DIR = PROJECT_DIR / "models"
SETTINGS_FILE = PROJECT_DIR / "settings.json"
MODELS_DIR.mkdir(exist_ok=True)

os.environ["HF_HOME"] = str(MODELS_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(MODELS_DIR)

# Find ffmpeg: winget install location or system PATH
_WINGET_FFMPEG = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Microsoft/WinGet/Packages"
    / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    / "ffmpeg-8.1-full_build/bin"
)
if _WINGET_FFMPEG.is_dir():
    os.environ["PATH"] = str(_WINGET_FFMPEG) + os.pathsep + os.environ.get("PATH", "")

# ── Model info ─────────────────────────────────────────────────────────────────
MODEL_INFO = {
    #  id          download_GB   vram_GB   speed_x  batch_size
    "large-v2":   (3.1,          6,        9,       8),
    "large-v3":   (3.1,          6,        9,       8),
    "medium":     (1.5,          4,        15,      16),
    "small":      (0.5,          2,        25,      16),
    "base":       (0.15,         1,        40,      16),
    "tiny":       (0.08,         1,        60,      16),
}
MODEL_IDS = list(MODEL_INFO.keys())

LANGUAGES = {
    "Auto Detect": None,
    "English": "en",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
}
AUDIO_EXTS = (
    ("Audio / Video", "*.mp3 *.mp4 *.wav *.m4a *.ogg *.flac *.mkv *.avi *.aac *.wma *.webm"),
    ("All files", "*.*"),
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_settings(d: dict):
    SETTINGS_FILE.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def _is_model_local(model_id: str) -> bool:
    d = MODELS_DIR / f"models--Systran--faster-whisper-{model_id}"
    if not d.is_dir():
        return False
    # Check snapshots dir has content (fully downloaded)
    snaps = d / "snapshots"
    if snaps.is_dir():
        for s in snaps.iterdir():
            if s.is_dir() and any(s.iterdir()):
                return True
    return False


def _get_vram_mb() -> int | None:
    """Return GPU VRAM in MB, or None if no CUDA GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_mem // 1024 ** 2
        return None
    except Exception:
        return None


def _dir_size_gb(path: Path) -> float:
    """Get total size of directory in GB."""
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except Exception:
        pass
    return total / (1024 ** 3)


# ── Settings Dialog ───────────────────────────────────────────────────────────
class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Settings")
        self.geometry("500x250")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._parent = parent
        pad = dict(padx=20, sticky="ew")

        ctk.CTkLabel(self, text="HuggingFace Token",
                     font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, pady=(20, 2), **pad)
        ctk.CTkLabel(self, text=(
            "Required for downloading speaker diarization models (first time only).\n"
            "Auto-loaded from HF_TOKEN env var if set.\n"
            "1. Create token at huggingface.co/settings/tokens\n"
            "2. Accept model agreements:\n"
            "   - huggingface.co/pyannote/speaker-diarization-community-1\n"
            "   - huggingface.co/pyannote/segmentation-3.0"),
            font=ctk.CTkFont(size=11), text_color="gray",
            justify="left").grid(row=1, column=0, **pad)

        self.token_var = ctk.StringVar(value=parent.token_var.get())
        ctk.CTkEntry(self, textvariable=self.token_var,
                     placeholder_text="hf_…").grid(row=2, column=0, pady=(10, 0), **pad)

        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.grid(row=3, column=0, pady=16, **pad)
        ctk.CTkButton(btn_row, text="Save", width=100, command=self._save).pack(
            side="right", padx=(8, 0))
        ctk.CTkButton(btn_row, text="Cancel", width=100, fg_color="transparent",
                      border_width=1, command=self.destroy).pack(side="right")

        self.grid_columnconfigure(0, weight=1)

    def _save(self):
        self._parent.token_var.set(self.token_var.get())
        self._parent._save_state()
        self.destroy()


# ── Environment Check Dialog ──────────────────────────────────────────────────
class EnvCheckDialog(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Environment Check")
        self.geometry("560x420")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        ctk.CTkLabel(self, text="Environment Status",
                     font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, columnspan=3, padx=20, pady=(16, 10), sticky="w")

        self._rows: list[ctk.CTkLabel] = []
        self._btns: list[ctk.CTkButton | None] = []
        self.grid_columnconfigure(1, weight=1)

        checks = [
            ("Python", self._check_python),
            ("PyTorch", self._check_torch),
            ("CUDA / GPU", self._check_cuda),
            ("WhisperX", self._check_whisperx),
            ("FFmpeg", self._check_ffmpeg),
            ("Whisper Model", self._check_model),
            ("HF Token", self._check_token),
            ("Diarization Model", self._check_diarize),
        ]

        for i, (name, check_fn) in enumerate(checks):
            r = i + 1
            ctk.CTkLabel(self, text=name, font=ctk.CTkFont(size=13)).grid(
                row=r, column=0, padx=(20, 10), pady=4, sticky="w")
            status = ctk.CTkLabel(self, text="Checking…", font=ctk.CTkFont(size=12),
                                   text_color="gray")
            status.grid(row=r, column=1, padx=5, pady=4, sticky="w")
            self._rows.append(status)

        # Refresh button
        ctk.CTkButton(self, text="Re-check", width=100,
                      command=self._run_checks).grid(
            row=len(checks) + 1, column=0, columnspan=3, pady=16)

        self._parent = parent
        self._checks = checks
        self.after(200, self._run_checks)

    def _run_checks(self):
        for i, (_, fn) in enumerate(self._checks):
            try:
                ok, detail = fn()
            except Exception as e:
                ok, detail = False, str(e)[:40]
            color = "#4CAF50" if ok else "#E74C3C"
            symbol = "OK" if ok else "Missing"
            self._rows[i].configure(text=f"{symbol}  —  {detail}", text_color=color)

    def _check_python(self):
        import sys
        v = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        return True, v

    def _check_torch(self):
        try:
            import torch
            return True, torch.__version__
        except ImportError:
            return False, "pip install torch"

    def _check_cuda(self):
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_memory // 1024**2
                return True, f"{name} ({vram} MB)"
            return False, "No CUDA GPU (will use CPU)"
        except Exception:
            return False, "Cannot detect"

    def _check_whisperx(self):
        try:
            import whisperx
            return True, f"v{whisperx.__version__}" if hasattr(whisperx, "__version__") else "Installed"
        except ImportError:
            return False, "pip install whisperx"

    def _check_ffmpeg(self):
        import shutil
        path = shutil.which("ffmpeg")
        if path:
            return True, path[:50]
        if _WINGET_FFMPEG.is_dir():
            return True, str(_WINGET_FFMPEG)[:50]
        return False, "winget install ffmpeg"

    def _check_model(self):
        mid = self._parent.model_var.get()
        if _is_model_local(mid):
            return True, f"{mid} (local)"
        return False, f"{mid} — will download on first use"

    def _check_token(self):
        token = self._parent.token_var.get().strip()
        if token:
            src = "env var" if os.environ.get("HF_TOKEN") else "settings"
            return True, f"Set ({src})"
        return False, "Not set — needed for diarization"

    def _check_diarize(self):
        d = MODELS_DIR / "models--pyannote--speaker-diarization-community-1"
        if d.is_dir() and any(d.rglob("*.yaml")):
            return True, "Cached locally"
        return False, "Will download on first diarization"


# ── Main App ──────────────────────────────────────────────────────────────────
class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Voice2Text4Meeting")
        self.geometry("960x720")
        self.minsize(800, 600)
        self.resizable(True, True)

        self._settings = _load_settings()
        self._job: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._log_queue: queue.Queue = queue.Queue()
        self._vram_mb: int | None = None

        # Token priority: env var HF_TOKEN > settings.json > manual input
        _token = os.environ.get("HF_TOKEN", "") or self._settings.get("hf_token", "")
        self.token_var = ctk.StringVar(value=_token)

        self._build_ui()
        self._load_state()
        self._poll_log()

        self.after(200, self._detect_device)

    # ── UI construction ────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        # ── Left panel ─────────────────────────────────────────────────────────
        left = ctk.CTkScrollableFrame(self, width=320, corner_radius=0)
        left.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left.grid_columnconfigure(0, weight=1)

        # Title + settings gear
        title_row = ctk.CTkFrame(left, fg_color="transparent")
        title_row.grid(row=0, column=0, sticky="ew")
        title_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(title_row, text="Voice2Text",
                     font=ctk.CTkFont(size=22, weight="bold")).grid(
            row=0, column=0, sticky="w", pady=(8, 0))
        ctk.CTkButton(title_row, text="Env", width=46, height=30,
                      font=ctk.CTkFont(size=12), fg_color="transparent",
                      border_width=1, command=self._open_env_check).grid(
            row=0, column=1, sticky="e", pady=(8, 0), padx=(0, 4))
        ctk.CTkButton(title_row, text="Settings", width=70, height=30,
                      font=ctk.CTkFont(size=12), fg_color="transparent",
                      border_width=1, command=self._open_settings).grid(
            row=0, column=2, sticky="e", pady=(8, 0))

        ctk.CTkLabel(left, text="Powered by WhisperX", font=ctk.CTkFont(size=12),
                     text_color="gray").grid(row=1, column=0, sticky="w")
        ctk.CTkLabel(left, text="by Jacob Zhu  2026", font=ctk.CTkFont(size=11),
                     text_color="#666").grid(row=2, column=0, sticky="w")

        self._sep(left, 3)

        # Audio file
        ctk.CTkLabel(left, text="Audio / Video File", font=ctk.CTkFont(weight="bold")).grid(
            row=4, column=0, sticky="w", pady=(6, 2))
        file_row = ctk.CTkFrame(left, fg_color="transparent")
        file_row.grid(row=5, column=0, sticky="ew")
        file_row.grid_columnconfigure(0, weight=1)
        self.file_var = ctk.StringVar()
        ctk.CTkEntry(file_row, textvariable=self.file_var,
                     placeholder_text="Select file…").grid(
            row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkButton(file_row, text="Browse", width=70,
                      command=self._browse_file).grid(row=0, column=1)

        self._sep(left, 6)

        # Output folder
        ctk.CTkLabel(left, text="Output Folder", font=ctk.CTkFont(weight="bold")).grid(
            row=6, column=0, sticky="w", pady=(6, 2))
        out_row = ctk.CTkFrame(left, fg_color="transparent")
        out_row.grid(row=7, column=0, sticky="ew")
        out_row.grid_columnconfigure(0, weight=1)
        self.out_var = ctk.StringVar(value=str(PROJECT_DIR / "output"))
        ctk.CTkEntry(out_row, textvariable=self.out_var).grid(
            row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkButton(out_row, text="Browse", width=70,
                      command=self._browse_out).grid(row=0, column=1)

        self._sep(left, 8)

        # Model selector
        ctk.CTkLabel(left, text="Model", font=ctk.CTkFont(weight="bold")).grid(
            row=9, column=0, sticky="w", pady=(6, 2))
        self.model_var = ctk.StringVar(value="large-v2")
        self.model_menu = ctk.CTkOptionMenu(
            left, values=MODEL_IDS, variable=self.model_var,
            command=self._on_model_change)
        self.model_menu.grid(row=10, column=0, sticky="ew")

        # Model info label (dynamic — updates on selection)
        self.model_info_label = ctk.CTkLabel(
            left, text="", font=ctk.CTkFont(size=11), justify="left")
        self.model_info_label.grid(row=11, column=0, sticky="w", pady=(2, 0))

        self._sep(left, 12)

        # Language
        ctk.CTkLabel(left, text="Language", font=ctk.CTkFont(weight="bold")).grid(
            row=13, column=0, sticky="w", pady=(6, 2))
        self.lang_var = ctk.StringVar(value="Auto Detect")
        ctk.CTkOptionMenu(left, values=list(LANGUAGES.keys()),
                          variable=self.lang_var).grid(row=14, column=0, sticky="ew")

        self._sep(left, 15)

        # Device badge
        ctk.CTkLabel(left, text="Device", font=ctk.CTkFont(weight="bold")).grid(
            row=16, column=0, sticky="w", pady=(6, 2))
        self.device_label = ctk.CTkLabel(left, text="Detecting…", text_color="gray",
                                          font=ctk.CTkFont(size=12))
        self.device_label.grid(row=17, column=0, sticky="w")

        self._sep(left, 18)

        # Speaker diarization
        ctk.CTkLabel(left, text="Speaker Diarization", font=ctk.CTkFont(weight="bold")).grid(
            row=19, column=0, sticky="w", pady=(6, 2))
        self.diarize_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(left, text="Identify speakers", variable=self.diarize_var).grid(
            row=20, column=0, sticky="w")
        ctk.CTkLabel(left, text="Requires HuggingFace token (see Settings)",
                     font=ctk.CTkFont(size=11), text_color="gray").grid(
            row=21, column=0, sticky="w")

        self._sep(left, 22)

        # Output formats
        ctk.CTkLabel(left, text="Output Formats", font=ctk.CTkFont(weight="bold")).grid(
            row=23, column=0, sticky="w", pady=(6, 2))
        fmt_frame = ctk.CTkFrame(left, fg_color="transparent")
        fmt_frame.grid(row=24, column=0, sticky="ew")
        self.fmt_txt = ctk.BooleanVar(value=True)
        self.fmt_srt = ctk.BooleanVar(value=True)
        self.fmt_json = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(fmt_frame, text="TXT  (plain text)", variable=self.fmt_txt).grid(
            row=0, column=0, sticky="w")
        ctk.CTkCheckBox(fmt_frame, text="SRT  (subtitles)", variable=self.fmt_srt).grid(
            row=1, column=0, sticky="w", pady=2)
        ctk.CTkCheckBox(fmt_frame, text="JSON (timestamps)", variable=self.fmt_json).grid(
            row=2, column=0, sticky="w")

        # ── Right panel ────────────────────────────────────────────────────────
        right = ctk.CTkFrame(self, corner_radius=8)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)

        top_row = ctk.CTkFrame(right, fg_color="transparent")
        top_row.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))
        top_row.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(top_row, text="Log", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w")
        ctk.CTkButton(top_row, text="Clear", width=60, height=24,
                      fg_color="transparent", border_width=1,
                      command=self._clear_log).grid(row=0, column=1, sticky="e")

        self.log_box = ctk.CTkTextbox(right, font=ctk.CTkFont(family="Consolas", size=12),
                                       state="disabled", wrap="word")
        self.log_box.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)

        # ── Bottom progress area ───────────────────────────────────────────────
        bottom = ctk.CTkFrame(self, corner_radius=8, fg_color=("gray90", "gray17"))
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        bottom.grid_columnconfigure(0, weight=1)

        # Step progress
        self.step_label = ctk.CTkLabel(
            bottom, text="Ready", font=ctk.CTkFont(size=13, weight="bold"))
        self.step_label.grid(row=0, column=0, sticky="w", padx=14, pady=(10, 2))

        self.step_progress = ctk.CTkProgressBar(bottom, height=16)
        self.step_progress.set(0)
        self.step_progress.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 2))

        self.step_detail = ctk.CTkLabel(
            bottom, text="", font=ctk.CTkFont(size=11), text_color="gray")
        self.step_detail.grid(row=2, column=0, sticky="w", padx=14)

        # Overall progress
        self.overall_label = ctk.CTkLabel(
            bottom, text="Overall", font=ctk.CTkFont(size=11), text_color="gray")
        self.overall_label.grid(row=3, column=0, sticky="w", padx=14, pady=(8, 2))

        self.overall_progress = ctk.CTkProgressBar(bottom, height=10)
        self.overall_progress.set(0)
        self.overall_progress.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 2))

        self.overall_detail = ctk.CTkLabel(
            bottom, text="", font=ctk.CTkFont(size=11), text_color="gray")
        self.overall_detail.grid(row=5, column=0, sticky="w", padx=14, pady=(0, 4))

        # Start / Stop button
        self.start_btn = ctk.CTkButton(
            bottom, text="Start", width=140, height=50,
            font=ctk.CTkFont(size=16, weight="bold"), command=self._toggle_job)
        self.start_btn.grid(row=0, column=1, rowspan=6, padx=(10, 14), pady=10)

    def _sep(self, parent, row):
        ctk.CTkFrame(parent, height=1, fg_color="#333").grid(
            row=row, column=0, sticky="ew", pady=6)

    # ── State ──────────────────────────────────────────────────────────────────
    def _load_state(self):
        s = self._settings
        if s.get("file"):
            self.file_var.set(s["file"])
        if s.get("output"):
            self.out_var.set(s["output"])
        if s.get("model") and s["model"] in MODEL_IDS:
            self.model_var.set(s["model"])
        if s.get("language"):
            self.lang_var.set(s["language"])
        if s.get("diarize"):
            self.diarize_var.set(True)
        if "fmt_txt" in s:
            self.fmt_txt.set(s["fmt_txt"])
        if "fmt_srt" in s:
            self.fmt_srt.set(s["fmt_srt"])
        if "fmt_json" in s:
            self.fmt_json.set(s["fmt_json"])

    def _save_state(self):
        _save_settings({
            "file": self.file_var.get(),
            "output": self.out_var.get(),
            "model": self.model_var.get(),
            "language": self.lang_var.get(),
            "hf_token": self.token_var.get(),
            "diarize": self.diarize_var.get(),
            "fmt_txt": self.fmt_txt.get(),
            "fmt_srt": self.fmt_srt.get(),
            "fmt_json": self.fmt_json.get(),
        })

    # ── UI callbacks ───────────────────────────────────────────────────────────
    def _browse_file(self):
        path = filedialog.askopenfilename(title="Select audio / video file",
                                           filetypes=AUDIO_EXTS)
        if path:
            self.file_var.set(path)

    def _browse_out(self):
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            self.out_var.set(path)

    def _open_settings(self):
        SettingsDialog(self)

    def _open_env_check(self):
        EnvCheckDialog(self)

    def _clear_log(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

    def _on_model_change(self, _=None):
        self._update_model_info()

    def _detect_device(self):
        try:
            import torch
            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                self._vram_mb = torch.cuda.get_device_properties(0).total_memory // 1024 ** 2
                self.device_label.configure(
                    text=f"GPU  {name}  ({self._vram_mb} MB)", text_color="#4CAF50")
            else:
                self._vram_mb = None
                self.device_label.configure(text="CPU only (no CUDA detected)",
                                             text_color="orange")
        except Exception:
            self._vram_mb = None
            self.device_label.configure(text="Unknown", text_color="gray")

        self._update_model_info()

    def _update_model_info(self):
        """Update model info label with local/download status and VRAM fit."""
        mid = self.model_var.get()
        dl_gb, vram_gb, _, _ = MODEL_INFO.get(mid, (0, 0, 9, 8))
        local = _is_model_local(mid)

        parts = []
        if local:
            parts.append("Local")
        else:
            parts.append(f"Download ~{dl_gb:.1f} GB")

        parts.append(f"VRAM ~{vram_gb} GB")

        if self._vram_mb is not None:
            vram_avail = self._vram_mb / 1024
            if vram_avail >= vram_gb:
                color = "#4CAF50"  # green
                parts.append("OK for your GPU")
            else:
                color = "#E74C3C"  # red
                parts.append(f"May not fit (you have {vram_avail:.1f} GB)")
        else:
            color = "gray"
            parts.append("CPU mode")

        self.model_info_label.configure(text="  |  ".join(parts), text_color=color)

    # ── Log ────────────────────────────────────────────────────────────────────
    def _log(self, msg: str):
        self._log_queue.put(msg)

    def _poll_log(self):
        try:
            while True:
                msg = self._log_queue.get_nowait()
                self.log_box.configure(state="normal")
                self.log_box.insert("end", msg + "\n")
                self.log_box.see("end")
                self.log_box.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(100, self._poll_log)

    def _set_step(self, step: int, total: int, label: str,
                  progress: float = 0.0, detail: str = ""):
        """Update step progress bar (determinate mode) from any thread."""
        overall = (step - 1 + progress) / total
        self.after(0, self._ui_set_step, step, total, label, progress, detail, overall)

    def _ui_set_step(self, step, total, label, progress, detail, overall):
        self.step_progress.configure(mode="determinate")
        self.step_label.configure(text=f"[{step}/{total}]  {label}")
        self.step_progress.set(max(0, min(1, progress)))
        self.step_detail.configure(text=detail)
        self.overall_progress.set(max(0, min(1, overall)))
        pct = int(overall * 100)
        self.overall_detail.configure(text=f"{pct}%")

    def _set_step_pulse(self, step: int, total: int, label: str, detail: str = ""):
        """Switch step progress bar to indeterminate (pulse) mode."""
        overall = (step - 1 + 0.5) / total
        self.after(0, self._ui_set_step_pulse, step, total, label, detail, overall)

    def _ui_set_step_pulse(self, step, total, label, detail, overall):
        self.step_label.configure(text=f"[{step}/{total}]  {label}")
        self.step_progress.configure(mode="indeterminate")
        self.step_progress.start()
        self.step_detail.configure(text=detail)
        self.overall_progress.set(max(0, min(1, overall)))
        pct = int(overall * 100)
        self.overall_detail.configure(text=f"{pct}%")

    def _stop_pulse(self):
        """Stop pulse animation and reset to determinate mode."""
        self.after(0, self._ui_stop_pulse)

    def _ui_stop_pulse(self):
        self.step_progress.stop()
        self.step_progress.configure(mode="determinate")

    def _ui_done(self, success, msg=""):
        self.start_btn.configure(text="Start", fg_color=["#3B8ED0", "#1F6AA5"],
                                  hover_color=["#36719F", "#144870"], state="normal")
        self._update_model_info()
        if success:
            self.step_label.configure(text="Done!")
            self.step_progress.set(1)
            self.overall_progress.set(1)
            self.overall_detail.configure(text="100%")
            self._log(f"\nFinished! Output -> {self.out_var.get()}")
        else:
            self.step_label.configure(text=f"Error: {msg[:50]}")
            self._log(f"\nError: {msg}")

    # ── Job control ────────────────────────────────────────────────────────────
    def _toggle_job(self):
        if self._job and self._job.is_alive():
            self._stop_event.set()
            self.start_btn.configure(text="Stopping…", state="disabled")
        else:
            self._run_job()

    def _run_job(self):
        audio_path = self.file_var.get().strip()
        out_dir = self.out_var.get().strip()
        hf_token = self.token_var.get().strip() or None

        if not audio_path:
            messagebox.showerror("Error", "Please select an audio file.")
            return
        if not os.path.exists(audio_path):
            messagebox.showerror("Error", f"File not found:\n{audio_path}")
            return
        if not out_dir:
            messagebox.showerror("Error", "Please select an output folder.")
            return
        if self.diarize_var.get() and not hf_token:
            messagebox.showerror("Error",
                "HuggingFace token required for speaker diarization.\n"
                "Click Settings to enter your token.")
            return

        self._save_state()
        self._stop_event.clear()
        self.start_btn.configure(text="Stop", fg_color="#C0392B",
                                  hover_color="#922B21")
        self._clear_log()
        self.step_progress.set(0)
        self.overall_progress.set(0)

        params = dict(
            audio_path=audio_path,
            out_dir=out_dir,
            model_name=self.model_var.get(),
            language=LANGUAGES[self.lang_var.get()],
            hf_token=hf_token,
            diarize=self.diarize_var.get(),
            fmt_txt=self.fmt_txt.get(),
            fmt_srt=self.fmt_srt.get(),
            fmt_json=self.fmt_json.get(),
        )

        self._job = threading.Thread(target=self._worker, kwargs=params, daemon=True)
        self._job.start()

    # ── Worker (runs in thread) ────────────────────────────────────────────────
    def _worker(self, audio_path, out_dir, model_name, language,
                hf_token, diarize, fmt_txt, fmt_srt, fmt_json):
        try:
            import torch
            import whisperx

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            total_steps = 5 if (diarize and hf_token) else 4

            self._log(f"{'─'*50}")
            self._log(f"  File   : {os.path.basename(audio_path)}")
            self._log(f"  Model  : {model_name}  |  Device: {device.upper()}")
            self._log(f"  Lang   : {language or 'auto-detect'}")
            self._log(f"{'─'*50}")

            # ── Step 1: Load model ──────────────────────────────────────────────
            is_local = _is_model_local(model_name)
            dl_gb = MODEL_INFO[model_name][0]

            if is_local:
                self._set_step(1, total_steps, "Loading model (local)…", 0.0)
                self._log("\n[1] Loading model from local cache…")
            else:
                self._set_step(1, total_steps, "Downloading model…", 0.0,
                               f"0 / ~{dl_gb:.1f} GB")
                self._log(f"\n[1] Downloading model '{model_name}' (~{dl_gb:.1f} GB)…")

            t0 = time.time()

            # Monitor download progress in a separate thread
            model_dir = MODELS_DIR / f"models--Systran--faster-whisper-{model_name}"
            dl_stop = threading.Event()

            if not is_local:
                def _dl_monitor():
                    while not dl_stop.is_set():
                        current = _dir_size_gb(model_dir)
                        frac = min(current / max(dl_gb, 0.01), 0.99)
                        self._set_step(
                            1, total_steps, "Downloading model…", frac,
                            f"{current:.2f} / ~{dl_gb:.1f} GB")
                        dl_stop.wait(1)

                mon = threading.Thread(target=_dl_monitor, daemon=True)
                mon.start()

            model = whisperx.load_model(
                model_name, device, compute_type=compute_type,
                download_root=str(MODELS_DIR),
            )
            dl_stop.set()
            elapsed_load = time.time() - t0
            self._set_step(1, total_steps, "Model loaded", 1.0,
                           f"{elapsed_load:.0f}s")
            self._log(f"      Done in {elapsed_load:.0f}s")

            if self._stop_event.is_set():
                raise InterruptedError("Stopped by user")

            # ── Step 2: Load audio ──────────────────────────────────────────────
            self._set_step(2, total_steps, "Loading audio…", 0.5)
            self._log("\n[2] Loading audio…")
            audio = whisperx.load_audio(audio_path)
            duration = len(audio) / 16000
            m, s = divmod(int(duration), 60)
            self._set_step(2, total_steps, "Audio loaded", 1.0, f"{m}m {s}s")
            self._log(f"      Duration: {m}m {s}s")

            if self._stop_event.is_set():
                raise InterruptedError("Stopped by user")

            # ── Step 3: Transcribe (pulse — no real progress available) ───────
            _, _, gpu_speed, batch_size = MODEL_INFO.get(model_name, (0, 0, 9, 8))
            est_speed = gpu_speed if device == "cuda" else 3
            est_seconds = duration / est_speed

            self._set_step_pulse(3, total_steps, "Transcribing…",
                                 f"~{est_seconds:.0f}s estimated")
            self._log(f"\n[3] Transcribing (~{est_seconds:.0f}s estimated)…")

            t_start = time.time()
            tx_stop = threading.Event()

            def _tx_timer():
                while not tx_stop.is_set():
                    elapsed = time.time() - t_start
                    self._set_step_pulse(
                        3, total_steps, "Transcribing…",
                        f"{elapsed:.0f}s elapsed  /  ~{est_seconds:.0f}s estimated")
                    tx_stop.wait(1)

            timer = threading.Thread(target=_tx_timer, daemon=True)
            timer.start()

            result = model.transcribe(audio, batch_size=batch_size, language=language)
            tx_stop.set()
            timer.join(timeout=2)
            self._stop_pulse()

            elapsed_tx = time.time() - t_start
            lang_detected = result.get("language", "?")
            segs = len(result.get("segments", []))
            speed = duration / elapsed_tx if elapsed_tx else 0

            self._set_step(3, total_steps, "Transcription done", 1.0,
                           f"{speed:.1f}x realtime  |  {segs} segments  |  {elapsed_tx:.0f}s")
            self._log(f"      Language : {lang_detected}")
            self._log(f"      Segments : {segs}")
            self._log(f"      Speed    : {speed:.1f}x realtime  ({elapsed_tx:.0f}s)")

            if self._stop_event.is_set():
                raise InterruptedError("Stopped by user")

            # ── Step 4: Align (pulse) ──────────────────────────────────────────
            self._set_step_pulse(4, total_steps, "Aligning word timestamps…")
            self._log(f"\n[4] Aligning word timestamps…")
            t_align = time.time()
            try:
                model_a, metadata = whisperx.load_align_model(
                    language_code=lang_detected, device=device)
                result = whisperx.align(
                    result["segments"], model_a, metadata, audio, device,
                    return_char_alignments=False)
                self._stop_pulse()
                elapsed_a = time.time() - t_align
                self._set_step(4, total_steps, "Alignment done", 1.0,
                               f"{elapsed_a:.0f}s")
                self._log(f"      Done in {elapsed_a:.0f}s")
            except Exception as e:
                self._stop_pulse()
                self._set_step(4, total_steps, "Alignment skipped", 1.0, str(e)[:40])
                self._log(f"      Skipped: {e}")

            if self._stop_event.is_set():
                raise InterruptedError("Stopped by user")

            # ── Step 5: Diarize ─────────────────────────────────────────────────
            if diarize and hf_token:
                self._set_step_pulse(5, total_steps, "Identifying speakers…",
                                     "Loading diarization model…")
                self._log(f"\n[5] Identifying speakers…")
                t_d = time.time()
                from whisperx.diarize import DiarizationPipeline
                diarize_model = DiarizationPipeline(token=hf_token, device=device)
                self._set_step_pulse(5, total_steps, "Identifying speakers…",
                                     "Running diarization…")
                diarize_segs = diarize_model(audio)
                result = whisperx.assign_word_speakers(diarize_segs, result)
                self._stop_pulse()
                elapsed_d = time.time() - t_d
                self._set_step(5, total_steps, "Diarization done", 1.0,
                               f"{elapsed_d:.0f}s")
                self._log(f"      Done in {elapsed_d:.0f}s")

            # ── Save outputs ────────────────────────────────────────────────────
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(audio_path))[0]
            saved = []

            if fmt_txt:
                p = os.path.join(out_dir, f"{base}.txt")
                with open(p, "w", encoding="utf-8") as f:
                    for seg in result["segments"]:
                        spk = f"[{seg['speaker']}] " if "speaker" in seg else ""
                        f.write(f"{spk}{seg['text'].strip()}\n")
                saved.append(f"{base}.txt")

            if fmt_srt:
                p = os.path.join(out_dir, f"{base}.srt")
                with open(p, "w", encoding="utf-8") as f:
                    for i, seg in enumerate(result["segments"], 1):
                        spk = f"[{seg['speaker']}] " if "speaker" in seg else ""
                        f.write(
                            f"{i}\n{_fmt(seg['start'])} --> {_fmt(seg['end'])}\n"
                            f"{spk}{seg['text'].strip()}\n\n")
                saved.append(f"{base}.srt")

            if fmt_json:
                p = os.path.join(out_dir, f"{base}.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                saved.append(f"{base}.json")

            self._log("\nSaved:")
            for s in saved:
                self._log(f"  -> {s}")

            total_time = time.time() - t0
            self._log(f"\nTotal time: {total_time/60:.1f} min")
            self.after(0, self._ui_done, True)

        except InterruptedError:
            self._log("\nStopped by user.")
            self.after(0, self._ui_done, False, "Stopped by user")
        except Exception as e:
            import traceback
            self._log(f"\n{type(e).__name__}: {e}")
            self._log(traceback.format_exc())
            self.after(0, self._ui_done, False, str(e))


def _fmt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


if __name__ == "__main__":
    app = App()
    app.mainloop()
