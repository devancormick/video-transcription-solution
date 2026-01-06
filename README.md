# Video Transcription Solution

Transcribe spoken content from static-laden video or audio files into text. Uses denoising and Whisper for robust transcription on noisy input.

## Requirements

- Python 3.9+
- ffmpeg (for video/audio decoding; install via system package manager)

## Install

```bash
pip install -r requirements.txt
```

## Usage

```python
from transcribe import transcribe

text = transcribe("path/to/video_or_audio.mp4")
print(text)
```

Optional arguments:

- `model_size`: Whisper model — `"tiny"`, `"base"`, `"small"`, `"medium"`, `"large"` (default: `"base"`).
- `language`: ISO language code (e.g. `"en"`) or `None` for auto-detect.

## Supported inputs

- Video: MP4, WebM, etc. (any format supported by ffmpeg).
- Audio: WAV, MP3, M4A, etc.

## License

Private. All rights reserved.
