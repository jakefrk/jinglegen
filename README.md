# JingleGen

**Live:** https://jakefrk.github.io/jinglegen

JingleGen analyzes an audio clip and returns an OpenRTB bid request snippet carrying its tempo, energy, brightness, texture and rhythm. It simulates a supply-side contextual targeting engine: a DSP could use these signals to pick an audio ad that matches the mood of what's playing.

![JingleGen screenshot](screenshot.png)

## How it works

- **Frontend:** a single static `index.html` on GitHub Pages.
- **Backend:** `lambda_function.py` on AWS Lambda (arm64, container image in ECR), exposed through a public Lambda Function URL.
- **Analysis:** librosa extracts features from the first 15 seconds; ffmpeg (via pydub) decodes mp3, m4a, ogg and so on.

It ships as a container image because librosa's scientific stack (scipy, numba, llvmlite, scikit-learn) is about 350 MB, over Lambda's 250 MB limit for zip deployments.

## API

```bash
curl -X POST "https://tyg5zab47qjgjm62ibsrkkxhby0ddywb.lambda-url.us-east-2.on.aws/" \
  -H "Content-Type: application/json" \
  -d "{\"filename\": \"track.mp3\", \"audio_data\": \"$(base64 < track.mp3 | tr -d '\n')\"}"
```

The response has `audio_analysis` (raw features) and `ortb_request`. Files can be up to about 4 MB. The first request after a quiet spell takes up to about 30 seconds while the function cold-starts.

## Deploying

```bash
REPO=554396310029.dkr.ecr.us-east-2.amazonaws.com/jinglegen
aws ecr get-login-password --region us-east-2 | docker login --username AWS --password-stdin "${REPO%%/*}"
docker build --platform linux/arm64 --provenance=false -t "${REPO}:latest" .
docker push "${REPO}:latest"
aws lambda update-function-code --region us-east-2 --function-name jinglegen --image-uri "${REPO}:latest"
```
