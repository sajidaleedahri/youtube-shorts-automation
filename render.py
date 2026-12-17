
import os
import json
import subprocess
import tempfile
import requests
from pathlib import Path

from kokoro import KPipeline

def run(cmd):
    subprocess.run(cmd, check=True)

def main():
    event_path = os.environ["GITHUB_EVENT_PATH"]
    with open(event_path, "r", encoding="utf-8") as f:
        event = json.load(f)

    payload = event.get("client_payload", {})
    title = payload.get("title", "YouTube Short")
    scenes = payload.get("scenes", [])
    clip_urls = payload.get("clip_urls", [])
    voice = payload.get("voice", "bf_alice")

    if not scenes:
        raise ValueError("No scenes received from n8n")

    lang = "b" if voice.startswith("b") else "a"
    pipeline = KPipeline(lang_code=lang)

    work = Path(tempfile.mkdtemp())
    parts = []

    for i, scene in enumerate(scenes):
        text = scene.get("text", "") if isinstance(scene, dict) else str(scene)
        if not text:
            continue

        audio_path = work / f"voice_{i}.wav"
        generator = pipeline(text, voice=voice)

        audio_parts = []
        for _, _, audio in generator:
            audio_parts.append(audio)

        if not audio_parts:
            continue

        import numpy as np
        import soundfile as sf
        sf.write(str(audio_path), np.concatenate(audio_parts), 24000)

        video_path = work / f"clip_{i}.mp4"
        if i < len(clip_urls) and clip_urls[i]:
            response = requests.get(clip_urls[i], timeout=60)
            response.raise_for_status()
            video_path.write_bytes(response.content)
        else:
            run([
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=black:s=1080x1920:d=8",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(video_path)
            ])

        output_path = work / f"part_{i}.mp4"
        run([
            "ffmpeg", "-y", "-i", str(video_path),
            "-i", str(audio_path),
            "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-c:a", "aac",
            "-shortest", "-pix_fmt", "yuv420p",
            str(output_path)
        ])
        parts.append(output_path)

    if not parts:
        raise ValueError("No video scenes could be rendered")

    list_file = work / "parts.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for part in parts:
            f.write(f"file '{part}'\n")

    final_video = work / "short.mp4"
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file), "-c", "copy", str(final_video)
    ])

    callback = os.environ["N8N_CALLBACK_URL"]
    token = os.environ["N8N_CALLBACK_TOKEN"]

    with open(final_video, "rb") as video:
        response = requests.post(
            callback,
            headers={"X-Render-Token": token},
            data={"title": title},
            files={"video": ("short.mp4", video, "video/mp4")},
            timeout=300
        )
    response.raise_for_status()
    print("Video sent successfully to n8n")

if __name__ == "__main__":
    main()
  
