"""Video / image helpers: resizing, codec fallback, browser-safe H.264 re-encode, housekeeping."""
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2


def get_ffmpeg() -> Optional[str]:
    """System ffmpeg if present, otherwise the binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def sanitize_fps(raw_fps: Optional[float], default: float = 25.0) -> float:
    """Returns a finite, bounded FPS value even when container metadata reports 0 or NaN."""
    try:
        val = float(raw_fps) if raw_fps is not None else default
        if not math.isfinite(val) or val <= 0.0 or val > 120.0:
            return default
        return val
    except (TypeError, ValueError):
        return default


def normalize_video_for_opencv(src: Path) -> Optional[Path]:
    """
    Transcodes unsupported/exotic input codecs (e.g. HEVC .mov, ProRes, VP9 .webm)
    into a standard H.264/yuv420p MP4 readable by OpenCV VideoCapture.
    """
    ffmpeg = get_ffmpeg()
    if not ffmpeg or not src.exists():
        return None
    dst = src.with_name(src.stem + "_normalized.mp4")
    cmd = [
        ffmpeg, "-y", "-threads", "1", "-i", str(src),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-an", str(dst),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=600)
        if result.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst
    except Exception:
        pass
    dst.unlink(missing_ok=True)
    return None


class FfmpegRawVideoWriter:
    """
    Direct ffmpeg stdin rawvideo writer implementing OpenCV VideoWriter's interface.
    Serves as a reliable fallback when OpenCV builds lack MP4/H.264 encoders.
    """

    def __init__(self, output_path: Path, fps: float, width: int, height: int):
        self.output_path = Path(output_path)
        self.width = max(2, width - (width % 2))
        self.height = max(2, height - (height % 2))
        self.fps = max(1.0, min(60.0, sanitize_fps(fps, 15.0)))
        self._proc: Optional[subprocess.Popen] = None
        self._opened = False

        ffmpeg = get_ffmpeg()
        if not ffmpeg:
            return

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.3f}",
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-threads", "1",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(self.output_path),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._opened = self._proc.stdin is not None
        except Exception:
            self._proc = None
            self._opened = False

    def isOpened(self) -> bool:
        return bool(self._opened and self._proc is not None and self._proc.poll() is None)

    def write(self, frame) -> None:
        if not self.isOpened() or self._proc is None or self._proc.stdin is None:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if not frame.flags["C_CONTIGUOUS"]:
            frame = frame.copy()
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            self._opened = False

    def release(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=120)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._opened = False


def open_video_writer(
    output_path: Path, fps: float, width: int, height: int
) -> Tuple[Optional[object], Path]:
    """
    Opens a video writer preferring single-pass FFmpeg H.264 (low RAM, browser-ready)
    with multi-codec OpenCV fallback when FFmpeg is unavailable.
    Always ensures even dimensions and valid parent directories.
    Returns (writer_or_none, actual_output_path).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w_even = max(2, int(width) - (int(width) % 2))
    h_even = max(2, int(height) - (int(height) % 2))
    safe_fps = max(1.0, min(60.0, sanitize_fps(fps, 15.0)))

    # Prefer single-pass FFmpeg H.264 pipe first: skips redundant mp4v + libx264 double encoding
    h264_target = output_path.with_name(output_path.stem + "_h264.mp4") if not output_path.stem.endswith("_h264") else output_path
    ff_writer = FfmpegRawVideoWriter(h264_target, safe_fps, w_even, h_even)
    if ff_writer.isOpened():
        return ff_writer, h264_target

    candidates = [
        (output_path, "mp4v"),
        (output_path, "avc1"),
        (output_path.with_suffix(".avi"), "MJPG"),
        (output_path.with_suffix(".avi"), "XVID"),
    ]
    for cand_path, fourcc_str in candidates:
        try:
            writer = cv2.VideoWriter(
                str(cand_path),
                cv2.VideoWriter_fourcc(*fourcc_str),
                safe_fps,
                (w_even, h_even),
            )
            if writer is not None and writer.isOpened():
                return writer, cand_path
            if writer is not None:
                writer.release()
        except Exception:
            pass

    return None, output_path


def make_browser_playable(src: Path) -> Path:
    """OpenCV's mp4v/avi output often fails to play in browsers. Re-encode to H.264 (yuv420p)."""
    src = Path(src)
    if not src.exists() or src.stat().st_size == 0:
        return src
    if src.stem.endswith("_h264") and src.suffix.lower() == ".mp4":
        return src

    ffmpeg = get_ffmpeg()
    if not ffmpeg:
        return src
    dst = src.with_name(src.stem + "_h264.mp4")
    cmd = [
        ffmpeg, "-y", "-threads", "1", "-i", str(src),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "1",
        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags", "+faststart", "-an", str(dst),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=900)
        if result.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            src.unlink(missing_ok=True)
            return dst
    except Exception:
        pass
    dst.unlink(missing_ok=True)
    return src


def resize_keep_aspect(frame, max_width: int):
    """Downscale to max_width (even dimensions, required by H.264). Never upscales."""
    h, w = frame.shape[:2]
    if max_width and w > max_width:
        scale = max_width / w
        w, h = max_width, int(h * scale)
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    if (w, h) != (frame.shape[1], frame.shape[0]):
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    return frame


def cleanup_old_files(directory: Path, days: int = 14):
    """Delete generated files older than `days` so outputs/ does not grow forever."""
    cutoff = time.time() - days * 86400
    for p in Path(directory).glob("*"):
        try:
            if p.is_file() and p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass
