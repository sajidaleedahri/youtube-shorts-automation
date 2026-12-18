#!/usr/bin/env python3
"""Render a 1080x1920, 30 FPS, 35-40 second YouTube Short.

Pipeline:
  1. Kokoro voiceover for every structured scene.
  2. Scene-wise Pixabay clip candidates from n8n, with black/invalid-clip rejection.
  3. Non-black animated gradient fallback when no candidate is usable.
  4. Synchronized captions, on-screen headings, Xfade transitions, generated music/SFX.
  5. FFmpeg verification of resolution, frame rate, duration and audio stream.
  6. Multipart callback to n8n (unless running as a manual test render).

No API keys or tokens are stored or printed by this script. Only the n8n callback
URL/token are read from environment variables injected by GitHub Actions secrets.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
import soundfile as sf

WIDTH = 1080
HEIGHT = 1920
FPS = 30
TRANSITION = 0.35
TARGET_MIN = 35.0
TARGET_MAX = 40.0
TARGET_FIT = 38.8
TARGET_EXTEND = 35.8
LEAD_IN = 0.10
SAMPLE_RATE = 48000


# PyTorch 2.16+ removed torch.jit.script, which curated-transformers imports via Kokoro/misaki.
# Provide a no-op decorator so importing the G2P stack succeeds on current CPU torch wheels.
try:
    import torch as _torch
    if not hasattr(_torch.jit, "script"):
        def _noop_torchscript(target=None, *args, **kwargs):
            if target is None:
                return lambda obj: obj
            return target
        _torch.jit.script = _noop_torchscript
except Exception:
    pass

def run(cmd: list[str], cwd: Path | None = None, capture: bool = False, check: bool = True):
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    if check and result.returncode != 0:
        details = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
        raise RuntimeError(
            f"Command failed ({Path(cmd[0]).name}, exit {result.returncode}): {details[-1200:]}"
        )
    return result


def parse_list(value, name: str, default=None):
    if value is None or value == "":
        if default is not None:
            return default
        raise ValueError(f"{name} is required")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON list")
    return value


def normalize_scenes(raw_scenes: list) -> list[dict]:
    scenes: list[dict] = []
    for index, scene in enumerate(raw_scenes):
        if isinstance(scene, str):
            scene = {"voiceover": scene}
        if not isinstance(scene, dict):
            continue
        voiceover = str(scene.get("voiceover") or scene.get("text") or "").strip()
        on_screen = str(scene.get("on_screen_text") or scene.get("headline") or "").strip()
        if not voiceover:
            continue
        scenes.append(
            {
                "index": index,
                "scene_number": scene.get("scene_number") or len(scenes) + 1,
                "voiceover": re.sub(r"\s+", " ", voiceover),
                "on_screen_text": re.sub(r"\s+", " ", on_screen),
                "visual_prompt": str(scene.get("visual_prompt") or ""),
                "requested_duration": float(scene.get("duration_seconds") or 0),
            }
        )
    if not scenes:
        raise ValueError("No scenes with voiceover text were received from n8n")
    return scenes


def _is_allowed_clip_url(url: str) -> bool:
    if url.startswith("https://"):
        return True
    # Allow localhost HTTP only for local renderer tests.
    return url.startswith("http://127.0.0.1:") or url.startswith("http://localhost:")


def normalize_clip_candidates(payload: dict, scene_count: int) -> list[list[str]]:
    scene_clips_raw = parse_list(payload.get("scene_clips", []), "scene_clips", default=[])
    legacy_urls = parse_list(payload.get("clip_urls", []), "clip_urls", default=[])
    candidates: list[list[str]] = []

    for index in range(scene_count):
        urls: list[str] = []
        entry = scene_clips_raw[index] if index < len(scene_clips_raw) else []
        if isinstance(entry, dict):
            entry = entry.get("candidate_urls") or entry.get("urls") or entry.get("url") or []
        if isinstance(entry, str):
            entry = [entry]
        if isinstance(entry, list):
            for item in entry:
                if isinstance(item, dict):
                    item = item.get("url")
                if isinstance(item, str):
                    url = item.strip()
                    if _is_allowed_clip_url(url) and url not in urls:
                        urls.append(url)
        if not urls and index < len(legacy_urls):
            legacy = legacy_urls[index]
            if isinstance(legacy, str) and _is_allowed_clip_url(legacy):
                urls.append(legacy)
        candidates.append(urls[:4])

    return candidates


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def trim_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return audio
    threshold = max(0.0025, peak * 0.015)
    active = np.where(np.abs(audio) > threshold)[0]
    if active.size == 0:
        return audio
    pad = int(sample_rate * 0.03)
    start = max(0, int(active[0]) - pad)
    end = min(audio.size, int(active[-1]) + pad + 1)
    return audio[start:end]


def resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or audio.size < 2:
        return audio
    target_length = max(1, int(round(len(audio) * target_rate / source_rate)))
    old_x = np.arange(len(audio), dtype=np.float64)
    new_x = np.linspace(0.0, len(audio) - 1.0, num=target_length, dtype=np.float64)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def synthesize_voiceover(scenes: list[dict], voice: str, work: Path) -> list[Path]:
    from kokoro import KPipeline

    lang_code = voice[0].lower() if voice and voice[0].lower() in {"a", "b", "e", "f", "h", "i", "j", "p", "z"} else "a"
    pipeline = KPipeline(lang_code=lang_code)

    total_words = sum(word_count(scene["voiceover"]) for scene in scenes)
    estimated_natural = max(total_words / 2.55, 1.0)
    speed = float(np.clip(estimated_natural / 33.0, 0.88, 1.30))
    print(f"Kokoro voiceover: voice={voice}, words={total_words}, speed={speed:.2f}")

    files: list[Path] = []
    for index, scene in enumerate(scenes):
        chunks = []
        for _, _, audio in pipeline(scene["voiceover"], voice=voice, speed=speed):
            if audio is not None and len(audio) > 0:
                chunks.append(np.asarray(audio, dtype=np.float32))
        if not chunks:
            raise RuntimeError(f"Kokoro returned no audio for scene {index + 1}")
        audio = trim_silence(np.concatenate(chunks), 24000)
        if audio.size < 100 or float(np.max(np.abs(audio))) < 1e-4:
            raise RuntimeError(f"Kokoro returned silent audio for scene {index + 1}")
        raw_path = work / f"speech_raw_{index}.wav"
        sf.write(str(raw_path), audio, 24000, subtype="PCM_16")
        files.append(raw_path)
    return files


def apply_atempo(source: Path, destination: Path, tempo: float) -> None:
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-filter:a", f"atempo={tempo:.6f}",
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
            str(destination),
        ]
    )


def wav_duration(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def fit_scene_durations(speech_files: list[Path], work: Path) -> tuple[list[Path], list[float]]:
    scene_count = len(speech_files)
    current_files = list(speech_files)
    durations = [wav_duration(path) for path in current_files]

    overlap = TRANSITION if scene_count > 1 else 0.0
    fixed_overhead = (overlap if scene_count > 1 else 0.0) + 0.15 * scene_count + 0.30
    total = sum(durations) + fixed_overhead

    # Keep long voiceovers inside the 35-40 second window with pitch-preserving speed-up.
    for attempt in range(2):
        if total <= TARGET_MAX:
            break
        allowed_speech = max(TARGET_FIT - fixed_overhead, 4.0)
        tempo = min(max(sum(durations) / allowed_speech, 1.001), 1.60)
        adjusted = []
        for index, source in enumerate(current_files):
            destination = work / f"speech_fit_{attempt}_{index}.wav"
            apply_atempo(source, destination, tempo)
            adjusted.append(destination)
        current_files = adjusted
        durations = [wav_duration(path) for path in current_files]
        total = sum(durations) + fixed_overhead
        print(f"Voiceover tempo adjusted x{tempo:.3f}")

    if total > TARGET_MAX + 0.05:
        raise RuntimeError(
            f"Voiceover is too long for a 35-40 second Short ({total:.1f}s even after speed-up). "
            "Shorten the scene voiceovers or ask Gemini for fewer words."
        )

    scene_durations = []
    for index, speech in enumerate(durations):
        duration = speech + (overlap if scene_count > 1 else 0.0) + 0.15
        if index == scene_count - 1:
            duration += 0.30
        scene_durations.append(duration)

    total = sum(scene_durations) - max(scene_count - 1, 0) * (TRANSITION if scene_count > 1 else 0.0)
    if total < TARGET_MIN:
        extra = (TARGET_EXTEND - total) / scene_count
        scene_durations = [duration + extra for duration in scene_durations]

    # Quantize to whole frames, rounding up so speech never gets cut.
    scene_durations = [math.ceil(duration * FPS) / FPS for duration in scene_durations]
    final_duration = sum(scene_durations) - max(scene_count - 1, 0) * (TRANSITION if scene_count > 1 else 0.0)

    if not (TARGET_MIN <= final_duration <= TARGET_MAX):
        raise RuntimeError(f"Could not fit final duration into 35-40 seconds (got {final_duration:.2f}s)")

    return current_files, scene_durations


def scene_timeline(scene_durations: list[float]) -> tuple[list[float], float]:
    starts = []
    cursor = 0.0
    for index, duration in enumerate(scene_durations):
        starts.append(cursor)
        if index < len(scene_durations) - 1:
            cursor += duration - TRANSITION
        else:
            cursor += duration
    return starts, cursor


def probe_video(path: Path) -> dict | None:
    result = run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,codec_name:format=duration",
            "-of", "json", str(path),
        ],
        capture=True,
    )
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = data.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    duration = float((data.get("format") or {}).get("duration") or 0)
    if width < 360 or height < 360:
        return None
    return {"width": width, "height": height, "duration": duration}


def download_candidate(url: str, destination: Path) -> None:
    headers = {"User-Agent": "youtube-shorts-automation/2.0 (Pixabay footage renderer)"}
    with requests.get(url, stream=True, timeout=(15, 120), headers=headers) as response:
        response.raise_for_status()
        total = 0
        with open(destination, "wb") as handle:
            for chunk in response.iter_content(chunk_size=256 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > 150 * 1024 * 1024:
                    raise ValueError("clip exceeds 150 MB safety limit")
                handle.write(chunk)
    if destination.stat().st_size < 2048:
        raise ValueError("downloaded clip is too small")


def rejected_as_black(path: Path, duration: float) -> tuple[bool, str]:
    window = min(max(duration, 0.5), 12.0)
    result = run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-t", f"{window:.2f}",
            "-vf",
            "fps=2,scale=160:-2,signalstats,"
            "metadata=print:key=lavfi.signalstats.YAVG:file=-,"
            "blackdetect=d=0.2:pix_th=0.08",
            "-an", "-f", "null", "-",
        ],
        capture=True,
    )
    y_values = [float(value) for value in re.findall(r"YAVG=([0-9.]+)", result.stdout or "")]
    black_seconds = sum(float(value) for value in re.findall(r"black_duration:([0-9.]+)", result.stderr or ""))

    if not y_values:
        return True, "could not sample video brightness"
    mean_luma = float(np.mean(y_values))
    max_luma = float(np.max(y_values))
    if max_luma < 18.0 or mean_luma < 12.0:
        return True, f"too dark/black (mean luma {mean_luma:.1f}, max {max_luma:.1f})"
    if black_seconds > window * 0.55:
        return True, f"mostly black frames ({black_seconds:.1f}s of {window:.1f}s)"
    return False, ""


def render_stock_clip(source: Path, destination: Path, duration: float) -> None:
    frames = int(round(duration * FPS))
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-stream_loop", "-1", "-i", str(source),
            "-vf",
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},fps={FPS},setsar=1,format=yuv420p,"
            "eq=contrast=1.03:saturation=1.06",
            "-frames:v", str(frames), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", str(FPS), "-pix_fmt", "yuv420p", "-g", "60",
            str(destination),
        ]
    )


def write_gradient_ppm(path: Path, seed: int) -> None:
    width, height = 540, 960
    palettes = [
        ((14, 42, 71), (34, 116, 165), (242, 183, 5)),
        ((25, 22, 74), (110, 48, 142), (255, 143, 112)),
        ((9, 53, 63), (24, 131, 140), (240, 213, 116)),
        ((32, 19, 47), (92, 44, 104), (255, 169, 130)),
    ]
    first, second, accent = palettes[seed % len(palettes)]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u = x / float(width - 1)
    v = y / float(height - 1)

    if seed % 2 == 0:
        uu, vv = u, v
    else:
        uu, vv = 1.0 - u, v

    c0 = np.array(first, dtype=np.float32)[None, None, :]
    c1 = np.array(second, dtype=np.float32)[None, None, :]
    c2 = np.array(accent, dtype=np.float32)[None, None, :]
    base = c0 * (1.0 - u[..., None]) + c1 * u[..., None]
    diagonal = np.clip((uu * 0.55 + vv * 0.75 - 0.45) * 1.8, 0.0, 1.0)[..., None]
    glow = np.exp(-(((u - 0.7) ** 2 + (v - 0.25) ** 2) / 0.08))[..., None]
    image = base * (1.0 - diagonal * 0.35) + c2 * diagonal * 0.35
    image = image + c2 * glow * 0.18
    vignette = 1.0 - 0.20 * ((u - 0.5) ** 2 + (v - 0.5) ** 2)
    image = np.clip(image * vignette[..., None], 0, 255).astype(np.uint8)

    with open(path, "wb") as handle:
        handle.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        handle.write(image.tobytes())


def render_fallback_clip(destination: Path, duration: float, seed: int, work: Path) -> None:
    image = work / f"fallback_{seed}.ppm"
    write_gradient_ppm(image, seed)
    frames = int(round(duration * FPS))
    pan_range = WIDTH * 0.10
    path = (
        f"scale={int(WIDTH * 1.1)}:{int(HEIGHT * 1.1)}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT}:x='(iw-ow)*0.5+{pan_range * 0.5:.2f}*sin(t*0.55+{seed})':"
        f"y='(ih-oh)*0.5+{(HEIGHT * 0.06) * 0.5:.2f}*cos(t*0.42+{seed})',"
        f"fps={FPS},setsar=1,format=yuv420p"
    )
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", str(FPS), "-i", str(image),
            "-vf", path, "-frames:v", str(frames), "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", str(FPS), "-pix_fmt", "yuv420p", "-g", "60",
            str(destination),
        ]
    )


def prepare_scene_clip(
    index: int,
    candidates: list[str],
    duration: float,
    work: Path,
) -> tuple[Path, dict]:
    destination = work / f"scene_{index}.mp4"
    for candidate_index, url in enumerate(candidates):
        temp_path = work / f"candidate_{index}_{candidate_index}.mp4"
        try:
            download_candidate(url, temp_path)
            info = probe_video(temp_path)
            if not info:
                raise ValueError("file has no usable video stream")
            if info["duration"] < 0.8:
                raise ValueError(f"clip too short ({info['duration']:.1f}s)")
            black, reason = rejected_as_black(temp_path, info["duration"])
            if black:
                raise ValueError(reason)
            render_stock_clip(temp_path, destination, duration)
            print(
                f"Scene {index + 1}: using stock candidate {candidate_index + 1} "
                f"({info['width']}x{info['height']}, {info['duration']:.1f}s)"
            )
            return destination, {
                "source": "pixabay_candidate",
                "candidate_index": candidate_index + 1,
                "candidate_count": len(candidates),
            }
        except Exception as exc:  # Download/codec/brightness failure -> try next candidate.
            host = urlparse(url).netloc or "unknown-host"
            print(f"Scene {index + 1}: rejected candidate {candidate_index + 1} from {host}: {exc}")
        finally:
            temp_path.unlink(missing_ok=True)

    render_fallback_clip(destination, duration, index, work)
    print(f"Scene {index + 1}: no usable stock clip; using non-black animated gradient fallback")
    return destination, {"source": "gradient_fallback", "candidate_index": None, "candidate_count": len(candidates)}


def combine_with_transitions(scene_files: list[Path], durations: list[float], destination: Path) -> None:
    if len(scene_files) == 1:
        shutil.copy2(scene_files[0], destination)
        return

    transitions = ["fade", "slideleft", "smoothleft", "wipeleft", "smoothup", "circleopen"]
    filters = []
    for index in range(len(scene_files)):
        filters.append(
            f"[{index}:v]fps={FPS},format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{index}]"
        )

    offset = durations[0] - TRANSITION
    previous_label = "v0"
    for index in range(1, len(scene_files)):
        output_label = "vfinal" if index == len(scene_files) - 1 else f"vx{index}"
        transition = transitions[(index - 1) % len(transitions)]
        filters.append(
            f"[{previous_label}][v{index}]xfade=transition={transition}:"
            f"duration={TRANSITION:.3f}:offset={offset:.4f}[{output_label}]"
        )
        previous_label = output_label
        if index < len(scene_files) - 1:
            offset += durations[index] - TRANSITION

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for scene_file in scene_files:
        cmd.extend(["-i", str(scene_file)])
    cmd.extend(
        [
            "-filter_complex", ";".join(filters),
            "-map", "[vfinal]",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", str(FPS), "-pix_fmt", "yuv420p", "-g", "60",
            str(destination),
        ]
    )
    run(cmd)


def ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds % 60
    return f"{hours}:{minutes:02d}:{remainder:05.2f}"


def clean_caption_text(text: str) -> str:
    text = re.sub(r"[\U00010000-\U0010FFFF]", "", text)
    text = text.replace("{", "(").replace("}", ")").replace("\\", "/")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_caption_chunks(text: str, max_words: int = 4, max_chars: int = 26) -> list[str]:
    words = clean_caption_text(text).split(" ")
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        if not word:
            continue
        tentative = current + [word]
        break_after_current = bool(current) and current[-1][-1:] in ".!?;:,"
        if current and (len(tentative) > max_words or len(" ".join(tentative)) > max_chars or break_after_current):
            chunks.append(" ".join(current))
            current = [word]
        else:
            current = tentative
    if current:
        chunks.append(" ".join(current))
    return chunks


def wrap_headline(text: str, width: int = 20, max_lines: int = 2) -> str:
    clean = clean_caption_text(text)
    if not clean:
        return ""
    words = clean.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        tentative = f"{current} {word}".strip()
        if current and len(tentative) > width:
            lines.append(current)
            current = word
            if len(lines) == max_lines:
                break
        else:
            current = tentative
    if current and len(lines) < max_lines:
        lines.append(current)
    if not lines:
        return ""
    if len(lines) == max_lines and len(" ".join(words)) > sum(len(line) for line in lines) + 1:
        lines[-1] = lines[-1].rstrip(" .") + "…"
    return "\\N".join(lines)


def write_ass_file(
    scenes: list[dict],
    scene_durations: list[float],
    scene_starts: list[float],
    speech_durations: list[float],
    path: Path,
) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Headline,DejaVu Sans,76,&H00FFFFFF,&H000000FF,&H00101828,&H96000000,-1,0,0,0,100,100,0,0,1,6,3,8,80,80,270,1
Style: Caption,DejaVu Sans,60,&H00FFFFFF,&H000000FF,&H00101828,&H96000000,-1,0,0,0,100,100,0,0,1,7,4,2,80,80,470,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    count = len(scenes)

    for index, scene in enumerate(scenes):
        start = scene_starts[index]
        duration = scene_durations[index]
        speech_duration = speech_durations[index]
        voice_start = start + LEAD_IN

        headline = wrap_headline(scene["on_screen_text"])
        if headline:
            headline_start = start + (0.0 if index == 0 else TRANSITION * 0.55)
            headline_end = start + duration - 0.08 if index == count - 1 else start + duration - TRANSITION - 0.05
            if headline_end - headline_start >= 0.6:
                events.append(
                    f"Dialogue: 1,{ass_timestamp(headline_start)},{ass_timestamp(headline_end)},"
                    f"Headline,,0,0,0,,{{\\fad(180,180)}}{headline}"
                )

        chunks = split_caption_chunks(scene["voiceover"])
        if not chunks:
            continue
        weights = [max(len(chunk), 1) + 1.2 for chunk in chunks]
        total_weight = sum(weights)
        next_voice_start = (
            scene_starts[index + 1] + LEAD_IN if index < count - 1 else voice_start + speech_duration + 0.25
        )
        cursor = voice_start
        for chunk_index, (chunk, weight) in enumerate(zip(chunks, weights)):
            chunk_end = voice_start + speech_duration * (sum(weights[: chunk_index + 1]) / total_weight)
            if chunk_index == len(chunks) - 1:
                chunk_end = voice_start + speech_duration + 0.05
            chunk_end = min(chunk_end, next_voice_start - 0.02)
            if chunk_end - cursor >= 0.08:
                events.append(
                    f"Dialogue: 0,{ass_timestamp(cursor)},{ass_timestamp(chunk_end)},"
                    f"Caption,,0,0,0,,{{\\fad(60,40)}}{clean_caption_text(chunk)}"
                )
            cursor = max(cursor, chunk_end)

    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def synthesize_music(duration: float, transition_times: list[float]) -> np.ndarray:
    """Generate a soft, original ambient bed plus subtle transition whooshes."""
    sample_rate = SAMPLE_RATE
    total_samples = int(round(duration * sample_rate))
    t = np.arange(total_samples, dtype=np.float64) / sample_rate
    left = np.zeros(total_samples, dtype=np.float64)
    right = np.zeros(total_samples, dtype=np.float64)

    chords = [
        (110.00, 220.00, 261.63, 329.63),   # A minor
        (87.31, 174.61, 220.00, 261.63),    # F major
        (130.81, 164.81, 196.00, 329.63),   # C major
        (98.00, 146.83, 196.00, 246.94),    # G major
    ]
    bar_length = 4.0
    bar_index = 0
    bar_start = 0.0
    while bar_start < duration:
        start_sample = int(bar_start * sample_rate)
        end_sample = min(total_samples, int((bar_start + bar_length + 0.7) * sample_rate))
        if end_sample <= start_sample:
            break
        local_t = np.arange(end_sample - start_sample, dtype=np.float64) / sample_rate
        local_len = local_t[-1] if len(local_t) > 1 else 1.0
        envelope = np.minimum(local_t / 0.7, 1.0) * np.minimum((local_len - local_t) / 0.7, 1.0)
        envelope = np.clip(envelope, 0.0, 1.0)
        chord = chords[bar_index % len(chords)]

        pad_l = np.zeros_like(local_t)
        pad_r = np.zeros_like(local_t)
        for note_index, frequency in enumerate(chord):
            vibrato = 0.12 * np.sin(2 * np.pi * (0.17 + note_index * 0.02) * local_t)
            weight = 0.55 if note_index == 0 else 0.34
            pad_l += weight * np.sin(2 * np.pi * frequency * 0.999 * local_t + vibrato)
            pad_r += weight * np.sin(2 * np.pi * frequency * 1.001 * local_t + vibrato + 0.25)
        pad_l *= envelope * 0.13
        pad_r *= envelope * 0.13
        left[start_sample:end_sample] += pad_l
        right[start_sample:end_sample] += pad_r

        # Gentle plucked arpeggio (half-second pulse, soft attack/decay).
        pulse = 0.5
        pulse_start = 0.0
        note_steps = [1, 2, 3, 2, 1, 3, 2, 3]
        step_index = 0
        while pulse_start < bar_length:
            p_start = start_sample + int(pulse_start * sample_rate)
            p_end = min(total_samples, p_start + int(0.6 * sample_rate))
            if p_end > p_start:
                pt = np.arange(p_end - p_start, dtype=np.float64) / sample_rate
                freq = chord[note_steps[step_index % len(note_steps)] % len(chord)] * 2.0
                pluck_env = (1.0 - np.exp(-pt / 0.012)) * np.exp(-pt / 0.19)
                tone = 0.085 * pluck_env * (
                    np.sin(2 * np.pi * freq * pt) + 0.28 * np.sin(2 * np.pi * freq * 2 * pt)
                )
                pan = 0.65 if step_index % 2 else 0.95
                left[p_start:p_end] += tone * (1.1 - pan)
                right[p_start:p_end] += tone * pan
            pulse_start += pulse
            step_index += 1

        # Low soft bass note per bar.
        bass_end = min(total_samples, start_sample + int(bar_length * sample_rate))
        if bass_end > start_sample:
            bt = np.arange(bass_end - start_sample, dtype=np.float64) / sample_rate
            bass_env = np.minimum(bt / 0.25, 1.0) * np.minimum((bt[-1] - bt) / 0.5, 1.0)
            bass = 0.12 * np.clip(bass_env, 0, 1) * np.sin(2 * np.pi * (chord[0] / 2.0) * bt)
            left[start_sample:bass_end] += bass
            right[start_sample:bass_end] += bass

        bar_start += bar_length
        bar_index += 1

    # Subtle whoosh around each visual transition.
    rng = np.random.default_rng(20261218)
    for transition_time in transition_times:
        start_time = max(0.0, transition_time - 0.12)
        length = 0.55
        w_start = int(start_time * sample_rate)
        w_end = min(total_samples, w_start + int(length * sample_rate))
        if w_end <= w_start:
            continue
        wt = np.arange(w_end - w_start, dtype=np.float64) / sample_rate
        progress = np.clip(wt / length, 0.0, 1.0)
        whoosh_env = np.sin(np.pi * progress) ** 2
        noise = rng.normal(0.0, 1.0, size=len(wt))
        smooth = np.convolve(noise, np.ones(18) / 18.0, mode="same")
        sweep = np.sin(2 * np.pi * (320.0 + 780.0 * progress) * wt)
        whoosh = 0.07 * whoosh_env * (smooth * 0.75 + sweep * 0.25)
        left[w_start:w_end] += whoosh * np.cos(np.pi * progress)
        right[w_start:w_end] += whoosh * np.sin(np.pi * progress)

    music = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(music))) if music.size else 0.0
    if peak > 1e-6:
        music = music * (0.30 / peak)
    return music.astype(np.float32)


def build_master_audio(
    speech_files: list[Path],
    speech_durations: list[float],
    scene_starts: list[float],
    scene_durations: list[float],
    final_duration: float,
    path: Path,
) -> None:
    total_samples = int(round(final_duration * SAMPLE_RATE))
    narration = np.zeros(total_samples, dtype=np.float32)
    for index, speech_file in enumerate(speech_files):
        audio, sample_rate = sf.read(str(speech_file), dtype="float32")
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        audio = resample_linear(audio, int(sample_rate), SAMPLE_RATE)
        voice_start = scene_starts[index] + LEAD_IN
        start_sample = int(round(voice_start * SAMPLE_RATE))
        max_samples = max(0, total_samples - start_sample)
        if max_samples <= 0:
            continue
        audio = audio[:max_samples]
        fade = min(int(0.006 * SAMPLE_RATE), len(audio) // 2)
        if fade > 0:
            audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        narration[start_sample:start_sample + len(audio)] += audio

    peak = float(np.max(np.abs(narration))) if narration.size else 0.0
    if peak > 1e-6:
        narration = narration * (0.92 / peak)

    transition_times = [
        scene_starts[index] for index in range(1, len(scene_starts))
    ]
    music = synthesize_music(final_duration, transition_times)

    sample_count = min(len(narration), len(music))
    narration = narration[:sample_count]
    music = music[:sample_count]

    # Simple voice ducking envelope so the narration stays clearly audible.
    kernel_size = max(1, int(0.18 * SAMPLE_RATE))
    if kernel_size % 2 == 0:
        kernel_size += 1
    half = kernel_size // 2
    padded = np.pad(np.abs(narration).astype(np.float64), (half, half), mode="edge")
    cumulative = np.concatenate(([0.0], np.cumsum(padded)))
    envelope = (cumulative[kernel_size:] - cumulative[:-kernel_size]) / kernel_size
    envelope = envelope[:sample_count]
    duck = 1.0 - 0.58 * np.clip(envelope * 7.0, 0.0, 1.0)
    mix = narration[:, None] * 0.96 + music * duck[:, None]
    mix_peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if mix_peak > 0.98:
        mix = mix * (0.98 / mix_peak)
    stereo = np.repeat(mix[:, None], 2, axis=1).astype(np.float32)
    sf.write(str(path), stereo, SAMPLE_RATE, subtype="PCM_16")


def burn_subtitles(source: Path, destination: Path, work: Path) -> None:
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-vf", "ass=subtitles.ass",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-r", str(FPS), "-pix_fmt", "yuv420p", "-g", "60",
            str(destination),
        ],
        cwd=work,
    )


def mux_audio(video: Path, audio: Path, destination: Path, duration: float) -> None:
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            "-t", f"{duration:.3f}", "-movflags", "+faststart",
            str(destination),
        ]
    )


def verify_output(path: Path) -> dict:
    result = run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,duration,sample_rate,channels:"
            "format=duration,size,bit_rate",
            "-of", "json", str(path),
        ],
        capture=True,
    )
    data = json.loads(result.stdout or "{}")
    streams = data.get("streams") or []
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not video_stream:
        raise RuntimeError("Rendered file has no video stream")
    if not audio_stream:
        raise RuntimeError("Rendered file has no audio stream")
    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    rate_text = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    numerator, _, denominator = rate_text.partition("/")
    fps = float(numerator) / float(denominator or 1) if float(denominator or 1) else 0.0
    duration = float((data.get("format") or {}).get("duration") or 0)
    size_bytes = int((data.get("format") or {}).get("size") or 0)

    if width != WIDTH or height != HEIGHT:
        raise RuntimeError(f"Rendered resolution is {width}x{height}, expected {WIDTH}x{HEIGHT}")
    if not (29.8 <= fps <= 30.2):
        raise RuntimeError(f"Rendered frame rate is {fps:.2f}, expected 30 FPS")
    if not (TARGET_MIN - 0.10 <= duration <= TARGET_MAX + 0.10):
        raise RuntimeError(f"Rendered duration is {duration:.2f}s, expected 35-40 seconds")

    summary = {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_seconds": round(duration, 2),
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name"),
        "audio_sample_rate": int(audio_stream.get("sample_rate") or 0),
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }
    print("Verified render: " + json.dumps(summary))
    return summary


def send_callback(video_path: Path, title: str, topic: str, test_callback_url: str = "") -> None:
    if test_callback_url:
        with open(video_path, "rb") as video:
            response = requests.post(
                test_callback_url,
                data={"title": title, "topic": topic},
                files={"video": ("short.mp4", video, "video/mp4")},
                timeout=300,
            )
        if response.status_code >= 300:
            raise RuntimeError(f"n8n test callback failed with HTTP {response.status_code}")
        print("Video sent successfully to n8n test callback")
        return
    callback_url = os.environ.get("N8N_CALLBACK_URL", "").strip()
    callback_token = os.environ.get("N8N_CALLBACK_TOKEN", "").strip()
    if not callback_url or not callback_token:
        raise RuntimeError("N8N_CALLBACK_URL and N8N_CALLBACK_TOKEN secrets are required")

    with open(video_path, "rb") as video:
        response = requests.post(
            callback_url,
            headers={"X-Render-Token": callback_token},
            data={"title": title, "topic": topic},
            files={"video": ("short.mp4", video, "video/mp4")},
            timeout=300,
        )
    if response.status_code >= 300:
        raise RuntimeError(f"n8n callback failed with HTTP {response.status_code}")
    print("Video sent successfully to n8n callback")


def main() -> None:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise RuntimeError("GITHUB_EVENT_PATH is not set")

    with open(event_path, "r", encoding="utf-8") as handle:
        event = json.load(handle)

    payload = event.get("client_payload") or {}
    inputs = event.get("inputs") or {}
    if isinstance(inputs.get("payload_json"), str) and inputs["payload_json"].strip():
        payload = json.loads(inputs["payload_json"])

    title = str(payload.get("title") or payload.get("topic") or "YouTube Short").strip()
    topic = str(payload.get("topic") or title).strip()
    voice = str(payload.get("voice") or "bf_alice").strip() or "bf_alice"

    scenes = normalize_scenes(parse_list(payload.get("scenes", []), "scenes"))
    clip_candidates = normalize_clip_candidates(payload, len(scenes))

    skip_callback_value = inputs.get("skip_callback")
    skip_callback = (
        skip_callback_value is True
        or str(skip_callback_value).strip().lower() == "true"
        or os.environ.get("RENDER_SKIP_CALLBACK", "").strip() == "1"
    )

    work = Path(tempfile.mkdtemp(prefix="ytshort_"))
    try:
        speech_files = synthesize_voiceover(scenes, voice, work)
        speech_files, scene_durations = fit_scene_durations(speech_files, work)
        speech_durations = [wav_duration(path) for path in speech_files]
        scene_starts, final_duration = scene_timeline(scene_durations)
        print(
            f"Timeline: {len(scenes)} scenes, total {final_duration:.2f}s "
            f"(scene durations: {[round(d, 2) for d in scene_durations]})"
        )

        scene_files: list[Path] = []
        for index, scene in enumerate(scenes):
            clip_path, source_info = prepare_scene_clip(
                index,
                clip_candidates[index],
                scene_durations[index],
                work,
            )
            scene_files.append(clip_path)

        combined = work / "combined.mp4"
        combine_with_transitions(scene_files, scene_durations, combined)

        ass_path = work / "subtitles.ass"
        write_ass_file(scenes, scene_durations, scene_starts, speech_durations, ass_path)

        master_audio = work / "master.wav"
        build_master_audio(
            speech_files,
            speech_durations,
            scene_starts,
            scene_durations,
            final_duration,
            master_audio,
        )

        subtitled = work / "subtitled.mp4"
        burn_subtitles(combined, subtitled, work)

        final_video = work / "short.mp4"
        mux_audio(subtitled, master_audio, final_video, final_duration)
        verify_output(final_video)

        output_copy = os.environ.get("RENDER_OUTPUT_PATH", "").strip()
        if output_copy:
            shutil.copy2(final_video, output_copy)
            print(f"Render copied to {output_copy}")

        if skip_callback:
            print("Callback skipped (manual test render mode)")
            return

        send_callback(final_video, title, topic, str(payload.get("test_callback_url") or "").strip())
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"RENDER_FAILED: {error}", file=sys.stderr)
        raise
