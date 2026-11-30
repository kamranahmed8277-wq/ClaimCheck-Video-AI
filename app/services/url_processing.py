import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import yt_dlp

from app.services.video_processing import FFMPEG_PATH
from app.services.gemini_transcription import transcribe_with_gemini


ALLOWED_DOMAINS = {
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "instagram.com",
    "facebook.com",
    "fb.watch",
    "vimeo.com",
    "dailymotion.com",
    "x.com",
    "twitter.com",
}

MAX_VIDEO_DURATION = 600


def is_supported_url(url: str) -> bool:
    """Allow HTTPS URLs from supported video platforms."""

    parsed = urlparse(url)

    if parsed.scheme != "https" or not parsed.hostname:
        return False

    hostname = parsed.hostname.lower().rstrip(".")

    return any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in ALLOWED_DOMAINS
    )


def normalize_video_url(url: str) -> str:
    """Normalize supported video URLs (such as YouTube Shorts) to standard watch URLs."""

    shorts_match = re.search(
        r"https?://(?:www\.|m\.)?youtube\.com/shorts/([A-Za-z0-9_-]{11})",
        url,
    )
    if shorts_match:
        return f"https://www.youtube.com/watch?v={shorts_match.group(1)}"

    return url


def _is_youtube_url(url: str) -> bool:
    hostname = (urlparse(url).hostname or "").lower().rstrip(".")
    return hostname in {"youtube.com", "youtu.be"} or hostname.endswith(
        (".youtube.com", ".youtu.be")
    )


def _build_ydl_options(url: str) -> dict:
    """Build yt-dlp options with JS runtime and optional proxy/cookie support."""

    options: dict = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "socket_timeout": 15,
        "retries": 2,
        "quiet": True,
        "no_warnings": False,
        "js_runtimes": {
            "deno": {},
            "node": {},
        },
    }

    if _is_youtube_url(url):
        options["extractor_args"] = {
            "youtube": {
                "player_client": ["default", "tv_samsung", "web_safari", "mweb"],
            }
        }

        proxy_url = os.getenv("PROXY_URL", "").strip()
        if proxy_url:
            options["proxy"] = proxy_url

        cookies_file = os.getenv("COOKIES_FILE", "").strip()
        if cookies_file and Path(cookies_file).is_file():
            options["cookiefile"] = cookies_file

    return options


def _resolve_stream_info(info: dict) -> tuple[str, dict]:
    """Return a playable media URL and HTTP headers from yt-dlp info dict."""

    if info.get("url"):
        return info["url"], info.get("http_headers") or {}

    formats = info.get("formats") or []
    for fmt in reversed(formats):
        fmt_url = fmt.get("url")
        if not fmt_url:
            continue
        if fmt.get("acodec") and fmt.get("acodec") != "none":
            headers = fmt.get("http_headers") or info.get("http_headers") or {}
            return fmt_url, headers

    for fmt in reversed(formats):
        if fmt.get("url"):
            headers = fmt.get("http_headers") or info.get("http_headers") or {}
            return fmt["url"], headers

    raise ValueError("No accessible audio stream was found.")


def process_video_url(url: str, mode: str = "auto") -> dict:
    """Extract audio from a public video URL and transcribe it.

    mode: "auto", "ur" (Urdu), or "en" (English).
    """

    if not is_supported_url(url):
        raise ValueError("Unsupported or invalid video URL.")

    if not Path(FFMPEG_PATH).is_file():
        raise RuntimeError("FFmpeg executable was not found. Check FFMPEG_PATH.")

    normalized_url = normalize_video_url(url)
    options = _build_ydl_options(normalized_url)
    audio_path = None

    try:
        # Stage 1: Resolve video metadata and audio stream.
        stage_started = time.perf_counter()

        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(normalized_url, download=False)

        print(
            "URL resolution:",
            round(time.perf_counter() - stage_started, 2),
            "seconds",
            flush=True,
        )

        if not info:
            raise ValueError("No accessible audio stream was found.")

        duration = info.get("duration")

        if duration is not None and duration > MAX_VIDEO_DURATION:
            raise ValueError("Video must be 10 minutes or shorter.")

        stream_url, headers = _resolve_stream_info(info)
        header_string = "".join(f"{key}: {value}\r\n" for key, value in headers.items())

        # Stage 2: Extract mono, 16 kHz audio to a temporary WAV.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            audio_path = audio_file.name

        command = [FFMPEG_PATH, "-nostdin", "-v", "error"]

        if header_string:
            command.extend(["-headers", header_string])

        command.extend(
            [
                "-i", stream_url,
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-t", str(MAX_VIDEO_DURATION),
                "-c:a", "pcm_s16le",
                "-y",
                audio_path,
            ]
        )

        stage_started = time.perf_counter()

        subprocess.run(
            command,
            check=True,
            timeout=120,
            capture_output=True,
            text=True,
        )

        print(
            "Audio extraction:",
            round(time.perf_counter() - stage_started, 2),
            "seconds",
            flush=True,
        )

        # Stage 3: Transcribe (Gemini first, local Whisper as fallback).
        stage_started = time.perf_counter()

        transcript = transcribe_with_gemini(audio_path, mode=mode)

        print(
            "Transcription:",
            round(time.perf_counter() - stage_started, 2),
            "seconds",
            flush=True,
        )

        return {
            "filename": Path(info.get("title") or "video").name,
            "transcript": transcript,
        }

    except yt_dlp.utils.DownloadError as exc:
        print(f"yt-dlp download error: {exc!r}", flush=True)

        raise ValueError(
            "Could not access the video audio stream. "
            "The video may be private or restricted."
        ) from exc

    except subprocess.CalledProcessError as exc:
        print(f"FFmpeg error: {exc.stderr}", flush=True)
        raise ValueError("FFmpeg could not extract audio from this video.") from exc

    except subprocess.TimeoutExpired as exc:
        raise ValueError("Audio extraction timed out.") from exc

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)