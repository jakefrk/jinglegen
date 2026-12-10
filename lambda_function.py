"""JingleGen Lambda: analyze an audio clip and wrap the signals in a mock OpenRTB bid request."""

import base64
import binascii
import io
import json
import logging
import os
import tempfile
import time
import uuid

import librosa
import numpy as np
from pydub import AudioSegment

logger = logging.getLogger()
logger.setLevel(logging.INFO)

ANALYSIS_SECONDS = 15  # Only the start of each clip is analyzed, to keep Lambda fast and cheap.

# CORS is handled by the Lambda Function URL config, so responses only set the content type.
HEADERS = {"Content-Type": "application/json"}


def _bucket(value, thresholds, labels):
    """Map a number onto a label: thresholds are descending, labels has one extra entry for the fallthrough."""
    for threshold, label in zip(thresholds, labels):
        if value > threshold:
            return label
    return labels[-1]


def load_audio(file_path):
    """Decode any ffmpeg-readable file to a mono float array, trimmed to ANALYSIS_SECONDS."""
    fmt = os.path.splitext(file_path)[1].lstrip(".") or None
    segment = AudioSegment.from_file(file_path, format=fmt)
    segment = segment[: ANALYSIS_SECONDS * 1000].set_channels(1)

    wav = io.BytesIO()
    segment.export(wav, format="wav")
    wav.seek(0)
    return librosa.load(wav, sr=None)


def analyze_audio(file_path):
    """Extract tempo, energy, brightness, instrument and rhythm features."""
    started = time.time()
    y, sr = load_audio(file_path)
    duration = len(y) / sr if sr else 0
    if duration == 0:
        raise ValueError("Audio file contains no samples.")

    # Mood / energy
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))

    # Harmonic vs percussive balance. Compare energy (mean square), not the raw
    # signal mean: the signal hovers around zero, which made the old ratio meaningless.
    harmonic, percussive = librosa.effects.hpss(y)
    harmonic_energy = float(np.mean(harmonic**2))
    percussive_energy = float(np.mean(percussive**2))
    total_energy = harmonic_energy + percussive_energy
    harmonic_ratio = harmonic_energy / total_energy if total_energy else 0.5

    # Tempo and rhythm
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])  # librosa >= 0.10 returns an array
    onset_count = len(librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr))
    rhythm_density = onset_count / duration

    logger.info("Analyzed %.1fs of audio at %d Hz in %.2fs", duration, sr, time.time() - started)

    return {
        "mood_energy": {
            "spectral_rolloff": rolloff,
            "spectral_bandwidth": bandwidth,
            "interpreted_energy": _bucket(rolloff, [3000, 1500], ["High", "Medium", "Low"]),
            "interpreted_brightness": _bucket(bandwidth, [2000], ["Bright", "Muted"]),
        },
        "instrument_analysis": {
            "harmonic_ratio": harmonic_ratio,
            "harmonic_energy_mean": harmonic_energy,
            "percussive_energy_mean": percussive_energy,
            "interpreted_instrument_type": _bucket(harmonic_ratio, [0.6, 0.4], ["Melodic", "Mixed", "Percussive"]),
        },
        "musical_characteristics": {
            "tempo_bpm": round(tempo),
            "onset_strength_mean": float(np.mean(onset_env)),
            "interpreted_style": _bucket(tempo, [120, 90], ["Fast-paced", "Medium-paced", "Slow-paced"]),
        },
        "rhythm_analysis": {
            "onset_count": onset_count,
            "rhythm_density_onsets_per_sec": rhythm_density,
            "interpreted_beat_density": _bucket(rhythm_density, [2, 1], ["High", "Medium", "Low"]),
        },
    }


def generate_ortb_request(analysis):
    """Build a mock OpenRTB 2.x bid request carrying the audio signals in imp.ext."""
    signals = {
        "energy_level": analysis["mood_energy"]["interpreted_energy"],
        "brightness": analysis["mood_energy"]["interpreted_brightness"],
        "instrument_type": analysis["instrument_analysis"]["interpreted_instrument_type"],
        "tempo_bpm": analysis["musical_characteristics"]["tempo_bpm"],
        "style": analysis["musical_characteristics"]["interpreted_style"],
        "beat_density": analysis["rhythm_analysis"]["interpreted_beat_density"],
        "onset_count": analysis["rhythm_analysis"]["onset_count"],
    }

    return {
        "id": f"bid-cloud-{uuid.uuid4()}",
        "imp": [{
            "id": "1",
            "audio": {"mimes": ["audio/mpeg", "audio/wav"], "minduration": 1, "maxduration": 15},
            "ext": {"custom_audio_signals": signals},
        }],
        "app": {
            "id": "jinglegen-cloud-app-v2",
            "name": "JingleGen Audio Analyzer (Cloud V2)",
            "bundle": "com.example.jinglegen.cloud",
            "publisher": {"id": "pub-cloud-jinglegen", "name": "JingleGen Cloud Services"},
        },
        "device": {"ua": "Unknown", "ip": "0.0.0.0", "devicetype": 2, "os": "Unknown"},
        "user": {"id": f"cloud-user-{uuid.uuid4()}"},
        "at": 1,  # first-price auction
        "tmax": 200,
        "regs": {"coppa": 0, "ext": {"gdpr": 0}},
    }


def _parse_event(event):
    """Accept both a direct JSON payload (non-proxy integration) and an API Gateway proxy event."""
    if isinstance(event.get("body"), str):
        body = event["body"]
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body)
        return json.loads(body)
    return event


def _response(status, body):
    return {"statusCode": status, "headers": HEADERS, "body": json.dumps(body)}


def lambda_handler(event, context):
    try:
        data = _parse_event(event)
        audio_b64 = data.get("audio_data")
        filename = data.get("filename") or "audio.mp3"
        if not audio_b64:
            raise ValueError("'audio_data' is missing from the request body.")
        try:
            audio_bytes = base64.b64decode(audio_b64, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("'audio_data' is not valid base64.")
    except (ValueError, json.JSONDecodeError) as e:
        logger.warning("Bad request: %s", e)
        return _response(400, {"error": str(e)})

    logger.info("Received %s (%d bytes)", filename, len(audio_bytes))
    suffix = os.path.splitext(filename)[1]  # ffmpeg uses the extension as a format hint
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir="/tmp") as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            analysis = analyze_audio(tmp.name)
    except Exception as e:
        logger.exception("Analysis failed for %s", filename)
        # Full details (e.g. ffmpeg output) go to CloudWatch; keep the client message short.
        reason = str(e).splitlines()[0] if str(e) else type(e).__name__
        return _response(422, {"error": f"Could not analyze this file: {reason}"})

    return _response(200, {
        "message": "Analysis successful",
        "audio_analysis": analysis,
        "ortb_request": generate_ortb_request(analysis),
    })
