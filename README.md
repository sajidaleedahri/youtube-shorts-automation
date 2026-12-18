# YouTube Shorts Automation

Zero-investment, Android-managed pipeline for generating original vertical YouTube Shorts with n8n, Gemini (existing configuration preserved), Pixabay scene-wise footage, Kokoro voiceover and a Python/FFmpeg renderer on GitHub Actions.

## What the renderer produces

- **Resolution / frame rate:** 1080x1920, 30 FPS, H.264 MP4 with AAC stereo audio.
- **Duration:** automatically fitted to **35–40 seconds** by pacing scene timing and preserving voiceover pitch.
- **Voiceover:** natural Kokoro TTS per scene (default `bf_alice`).
- **Subtitles:** word-chunked captions synchronised to each scene's audio, with safe-area margins for Shorts UI.
- **On-screen text:** per-scene headline overlay.
- **Visuals:** scene-wise Pixabay clip candidates selected by relevance and orientation; invalid, too-short or too-darm/black clips are rejected. If no candidate is usable, the renderer creates a non-black animated gradient fallback scene (never a random black clip).
- **Transitions, music and SFX:** Xfade transitions between scenes, an original procedurally generated ambient music bed and soft transition whooshes. No paid music or stock subscriptions are used.
- **Self-verification:** before callback, `ffprobe` verifies resolution, 30 FPS, 35–40 second duration, video codec and audio stream.

## n8n workflow flow

### Daily generation branch

`Daily at 9 AM` → `Channel Settings` → `Generate 3 Shorts` (Gemini, unchanged)

From `Generate 3 Shorts` there are two branches:

1. **Logging:** `Extract Shorts` → `One Item per Short` → `Format Sheet Row` → duplicate check against the Google Sheet → `Save to Content Sheet` (status `Pending Approval`).
2. **Voiceover and footage:** `Vibes AI Prompt Builder ` → `Code in JavaScript4` → `Gemini TTS Voiceover` (unchanged) → `Build WAV Audio` → `Upload file` → `Share Audio Link` → per-scene Pixabay search queries → `Find Stock Footage` (Pixabay API credential) → scene-wise selection and de-duplication → `Dispatch GitHub Render` (GitHub API credential) → GitHub Actions renderer → callback to n8n.

The Pixabay API key stays in the n8n credential `Pixabay API Key (Sajid)`; it is never placed in node parameters, source code or logs. The renderer only downloads the public CDN URLs returned by Pixabay and does not embed an API key.

### Approval branch

`Hourly Approval Check (disabled)` → `Get Approved Rows` → dedupe/approval gate → `Has Video File` → `Download Video File` → `Upload to YouTube` (always **private**) → `Mark as Published`.

- Automatic schedule trigger remains disabled and the workflow is not published/activated without explicit approval.
- A human must change `Status` in the Google Sheet to `Approved`. Only rows with `Status = Approved`, a `Video URL` and an empty `YouTube ID` pass the gate.
- Rows with an existing `YouTube ID` and duplicate titles are skipped to prevent duplicate uploads.
- YouTube uploads are private only; public publishing requires a separate manual decision.

### Callback branch

`GitHub Render Callback` → `Save GitHub Video to Drive` → `Share GitHub Video Link` → `Write GitHub Video URL to Sheet`.

The webhook uses `Header Auth account`; the renderer sends the header `X-Render-Token` with the value from the GitHub Actions secret `N8N_CALLBACK_TOKEN`. The callback URL comes from `N8N_CALLBACK_URL`. It saves the MP4 in Google Drive and writes the Drive URL back to the matching `Title` row.

## GitHub Actions secrets

Configure these under **Settings → Secrets and variables → Actions** (values are never committed):

| Secret | Used for |
|---|---|
| `N8N_CALLBACK_URL` | Production webhook URL of the n8n `GitHub Render Callback` node |
| `N8N_CALLBACK_TOKEN` | Value of the `X-Render-Token` header expected by `Header Auth account` |

No paid GitHub plan is required: the repository is public, so standard GitHub-hosted Actions minutes are free. A Kokoro model/pip cache reduces repeat setup time.

## Manual test render (no YouTube upload)

Use **Actions → Render Short → Run workflow** with:

- `payload_json`: JSON containing at least `title`, `scenes` (with `voiceover`, `on_screen_text`) and optionally `scene_clips` (array of arrays of candidate MP4 URLs). Empty `scene_clips` exercises the non-black gradient fallback.
- `skip_callback`: leave `true` to skip n8n and download the verified MP4 from the run artifacts.

Example:

```json
{
  "title": "Manual renderer test",
  "voice": "bf_alice",
  "scenes": [
    {"voiceover": "This is a manual renderer test for the vertical short pipeline.", "on_screen_text": "Renderer Test"},
    {"voiceover": "Kokoro voiceover, captions, transitions and music are checked locally.", "on_screen_text": "Audio & Captions"},
    {"voiceover": "The final file must be 1080 by 1920 at thirty frames per second.", "on_screen_text": "1080 x 1920"},
    {"voiceover": "It must stay between thirty five and forty seconds before callback.", "on_screen_text": "35–40 seconds"}
  ],
  "scene_clips": [[], [], [], []]
}
```

## Free-tier and safety notes

- Uses free/open-source tools: n8n plan already owned, GitHub Actions for public repositories, Gemini free API limits (existing configuration untouched), Pixabay API free tier, Kokoro open-source TTS, FFmpeg.
- Pixabay rate limits: the workflow makes one request per scene per Short and batches requests (3–7 requests per Short, about 21/day for 3 Shorts), staying well within the documented API limits. `safesearch=true` and relevant keyword queries are used.
- Do not commit API keys, callback tokens, OAuth secrets or credential files.
- Failed Pixabay lookups fall back safely to the non-black gradient visual instead of stopping the render; the renderer prints clear rejection reasons and fails with a readable `RENDER_FAILED` message if verification fails.
