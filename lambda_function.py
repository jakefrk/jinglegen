import json
import base64
import os
import librosa
import numpy as np
from datetime import datetime
import time
import uuid # Can be used for unique filenames if needed
from pydub import AudioSegment
import io
# import boto3 # Commented out for now, not used in this simplified version
# import requests # Was in old file, not used here
# import botocore # Was in old file, not used here

# --- Core Audio Analysis Logic (from app.py) ---
def analyze_audio(file_path):
    """Extract detailed audio features using librosa"""
    print(f"[{time.strftime('%H:%M:%S')}] Starting analysis for: {file_path}")
    start_time = time.time()

    try:
        print(f"[{time.strftime('%H:%M:%S')}] Loading audio with pydub/ffmpeg...")
        load_start = time.time()
        
        # Use pydub to open the file, which is more robust with ffmpeg
        # The file extension is important for pydub to know the format
        file_extension = os.path.splitext(file_path)[1].lstrip('.')
        audio_segment = AudioSegment.from_file(file_path, format=file_extension)

        # Convert to mono if it's stereo
        if audio_segment.channels > 1:
            audio_segment = audio_segment.set_channels(1)

        # Export to a format librosa understands well (WAV) in-memory
        wav_buffer = io.BytesIO()
        audio_segment.export(wav_buffer, format="wav")
        wav_buffer.seek(0)

        # Load the WAV data from the in-memory buffer using librosa
        # We limit the duration here
        y, sr = librosa.load(wav_buffer, duration=15.0, sr=None) # sr=None to preserve original sample rate from pydub
        
        print(f"[{time.strftime('%H:%M:%S')}] Audio loaded via pydub in {time.time() - load_start:.2f}s. Sample rate: {sr}, Duration of y: {len(y)/sr:.2f}s")

        # Mood/Energy Analysis
        print(f"[{time.strftime('%H:%M:%S')}] Calculating spectral rolloff...")
        rolloff_start = time.time()
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        print(f"[{time.strftime('%H:%M:%S')}] Spectral rolloff calculated in {time.time() - rolloff_start:.2f}s.")

        print(f"[{time.strftime('%H:%M:%S')}] Calculating spectral bandwidth...")
        bandwidth_start = time.time()
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        print(f"[{time.strftime('%H:%M:%S')}] Spectral bandwidth calculated in {time.time() - bandwidth_start:.2f}s.")

        # Instrument Analysis
        print(f"[{time.strftime('%H:%M:%S')}] Performing HPSS...")
        hpss_start = time.time()
        harmonic, percussive = librosa.effects.hpss(y)
        print(f"[{time.strftime('%H:%M:%S')}] HPSS completed in {time.time() - hpss_start:.2f}s.")
        
        harmonic_sum = np.mean(harmonic)
        percussive_sum = np.mean(percussive)
        if harmonic_sum + percussive_sum == 0:
            harmonic_ratio = 0.5
        else:
            harmonic_ratio = harmonic_sum / (harmonic_sum + percussive_sum)
        print(f"[{time.strftime('%H:%M:%S')}] Harmonic ratio calculated.")

        # Musical Characteristics
        print(f"[{time.strftime('%H:%M:%S')}] Calculating onset strength...")
        onset_env_start = time.time()
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        print(f"[{time.strftime('%H:%M:%S')}] Onset strength calculated in {time.time() - onset_env_start:.2f}s.")

        print(f"[{time.strftime('%H:%M:%S')}] Tracking beat...")
        beat_track_start = time.time()
        tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        print(f"[{time.strftime('%H:%M:%S')}] Beat tracked in {time.time() - beat_track_start:.2f}s. Tempo: {tempo}")

        # Rhythm Analysis
        print(f"[{time.strftime('%H:%M:%S')}] Detecting onsets...")
        onset_detect_start = time.time()
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
        print(f"[{time.strftime('%H:%M:%S')}] Onsets detected in {time.time() - onset_detect_start:.2f}s. Count: {len(onset_frames)}")
        
        audio_duration_seconds = len(y) / sr
        if audio_duration_seconds == 0:
            rhythm_density = 0
        else:
            rhythm_density = len(onset_frames) / audio_duration_seconds
        print(f"[{time.strftime('%H:%M:%S')}] Rhythm density calculated.")

        raw_analysis_results = {
            'mood_energy': {
                'spectral_rolloff': float(spectral_rolloff),
                'spectral_bandwidth': float(spectral_bandwidth),
                'interpreted_energy': 'High' if spectral_rolloff > 3000 else 'Medium' if spectral_rolloff > 1500 else 'Low',
                'interpreted_brightness': 'Bright' if spectral_bandwidth > 2000 else 'Muted'
            },
            'instrument_analysis': {
                'harmonic_ratio': float(harmonic_ratio),
                'harmonic_energy_mean': float(harmonic_sum),
                'percussive_energy_mean': float(percussive_sum),
                'interpreted_instrument_type': 'Melodic' if harmonic_ratio > 0.6 else 'Percussive' if harmonic_ratio < 0.4 else 'Mixed'
            },
            'musical_characteristics': {
                'tempo_bpm': int(tempo) if tempo else 0,
                'onset_strength_mean': float(np.mean(onset_env)),
                'interpreted_style': 'Fast-paced' if tempo and tempo > 120 else 'Medium-paced' if tempo and tempo > 90 else 'Slow-paced'
            },
            'rhythm_analysis': {
                'onset_count': len(onset_frames),
                'rhythm_density_onsets_per_sec': float(rhythm_density),
                'interpreted_beat_density': 'High' if rhythm_density > 2 else 'Medium' if rhythm_density > 1 else 'Low'
            }
        }
        print(f"[{time.strftime('%H:%M:%S')}] Analysis dictionary populated.")
        total_time = time.time() - start_time
        print(f"[{time.strftime('%H:%M:%S')}] Total analysis time: {total_time:.2f}s")
        return raw_analysis_results

    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] Error during audio analysis: {e}")
        import traceback
        traceback.print_exc() 
        return {"error": str(e), "trace": traceback.format_exc()}

# --- ORTB Request Generation (Adapted from app.py) ---
def generate_ortb_request(raw_audio_analysis_data, transcribed_text=""):
    """Generate a mock ORTB bid request with selected audio signals for cloud context"""
    
    ortb_signals = {
        "energy_level": raw_audio_analysis_data.get('mood_energy', {}).get('interpreted_energy', 'N/A'),
        "brightness": raw_audio_analysis_data.get('mood_energy', {}).get('interpreted_brightness', 'N/A'),
        "instrument_type": raw_audio_analysis_data.get('instrument_analysis', {}).get('interpreted_instrument_type', 'N/A'),
        "tempo_bpm": raw_audio_analysis_data.get('musical_characteristics', {}).get('tempo_bpm', 0),
        "style": raw_audio_analysis_data.get('musical_characteristics', {}).get('interpreted_style', 'N/A'),
        "beat_density": raw_audio_analysis_data.get('rhythm_analysis', {}).get('interpreted_beat_density', 'N/A'),
        "onset_count": raw_audio_analysis_data.get('rhythm_analysis', {}).get('onset_count', 0)
    }
    # Transcription is not part of the core analysis for now
    # if transcribed_text:
    #     ortb_signals["transcribed_text_snippet"] = transcribed_text[:256]

    # Generate a unique bid ID, suitable for cloud context
    bid_id = f"bid-cloud-{uuid.uuid4()}"

    return {
        "id": bid_id,
        "imp": [{
            "id": "1", # Impression ID
            "audio": {
                "mimes": ["audio/mpeg", "audio/wav"], 
                "minduration": 1, # Minimum ad duration in seconds
                "maxduration": 15, # Maximum ad duration in seconds (can be adjusted)
            },
            "ext": {
                "custom_audio_signals": ortb_signals 
            }
        }],
        "app": { 
            "id": "jinglegen-cloud-app-v2",
            "name": "JingleGen Audio Analyzer (Cloud V2)",
            "bundle": "com.example.jinglegen.cloud", # Example bundle ID
            "publisher": {
                "id": "pub-cloud-jinglegen", # Example publisher ID
                "name": "JingleGen Cloud Services"
            }
        },
        "device": { # These would ideally be populated from the actual request if available via API Gateway
            "ua": "Unknown", 
            "ip": "0.0.0.0",   
            "devicetype": 2, # Example: Mobile (can be refined based on actual client info)
            "os": "Unknown" 
        },
        "user": { 
            "id": f"cloud-user-{uuid.uuid4()}" # Example unique user ID
        },
        "at": 1, # Auction type (1 = First Price, 2 = Second Price Plus)
        "tmax": 200, # Timeout for submitting the bid in milliseconds
        "regs": { 
            "coppa": 0, 
            "ext": { "gdpr": 0 } # Placeholder, real values depend on user context
        }
    }

# --- Lambda Handler ---
def lambda_handler(event, context):
    print("--- JINGLEGEN LAMBDA (v3-final) ---")
    print(f"LAMBDA EVENT: {json.dumps(event)}")

    try:
        # The event itself is the JSON payload from the API Gateway.
        # No need to parse event['body'].
        data = event

        audio_b64 = data.get('audio_data')
        filename = data.get('filename', 'default_audio.mp3') # Default filename if not provided

        if not audio_b64:
            raise ValueError("'audio_data' not found in JSON payload.")

        # --- Process the audio file ---
        print(f"Received file: {filename}. Decoding base64 data.")
        audio_bytes = base64.b64decode(audio_b64)
        
        # Create a temporary file in the /tmp directory, which is writable in Lambda
        # The filename extension is important for pydub/ffmpeg to identify the format
        file_extension = os.path.splitext(filename)[1]
        temp_file_path = f"/tmp/{uuid.uuid4()}{file_extension}"

        with open(temp_file_path, "wb") as f:
            f.write(audio_bytes)
        
        print(f"File saved to temporary path: {temp_file_path}")

        # --- Perform Analysis and Generate ORTB ---
        raw_analysis = analyze_audio(temp_file_path)
        if "error" in raw_analysis:
            # Pass the error through if analysis fails
            raise Exception(f"Analysis failed: {raw_analysis['error']}")

        ortb_request = generate_ortb_request(raw_analysis)
        
        # --- Clean up temporary file ---
        os.remove(temp_file_path)
        print(f"Temporary file {temp_file_path} removed.")

        # --- Prepare the successful response ---
        response_body = {
            "message": "Analysis successful",
            "audio_analysis": raw_analysis,
            "ortb_request": ortb_request
        }

        return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*", # Allow all origins
                "Access-Control-Allow-Headers": "Content-Type,X-Amz-Date,Authorization,X-Api-Key,X-Amz-Security-Token",
                "Access-Control-Allow-Methods": "POST,OPTIONS"
            },
            "body": json.dumps(response_body)
        }

    except Exception as e:
        print(f"Error in lambda_handler: {e}")
        import traceback
        traceback.print_exc()
        
        # --- Prepare the error response ---
        return {
            "statusCode": 400, # Using 400 for client-side/payload errors
            "headers": {
                "Content-Type": "application/json",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Content-Type,X-Amz-Date,Authorization,X-Api-Key,X-Amz-Security-Token",
                "Access-Control-Allow-Methods": "POST,OPTIONS"
            },
            "body": json.dumps({"error": str(e)})
        }

# To test locally (example structure, won't run MediaConvert/Transcribe)
if __name__ == '__main__':
    # This __main__ block is for local testing of the functions if needed,
    # but the lambda_handler itself is typically invoked by the Lambda runtime.
    # You would need to mock an 'event' object.
    
    # Example of creating a dummy base64 audio file for testing:
    # Create a dummy wav file (e.g., using scipy.io.wavfile.write)
    # then base64 encode it.
    # For now, this is just a conceptual placeholder for local tests.

    print("Lambda function module loaded. Define a mock event and context to test lambda_handler locally.")
    
    # mock_event_body_json = {
    #     "audio_data": "BASE64_ENCODED_STRING_OF_A_SHORT_AUDIO_CLIP_HERE",
    #     "filename": "test.mp3" 
    # }
    # mock_event = {
    #     "body": json.dumps(mock_event_body_json),
    #     "isBase64Encoded": False # If body is JSON string, this is False. If body is direct base64, this is True.
    #                            # If body is JSON and audio_data is base64 within it, still False for event.isBase64Encoded
    # }
    # mock_context = {}
    # response = lambda_handler(mock_event, mock_context)
    # print("\nLAMBDA HANDLER RESPONSE:\n", json.dumps(response, indent=2))
