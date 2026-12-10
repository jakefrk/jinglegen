# JingleGen Lambda container image.
# A container image (up to 10 GB) is needed because librosa's scientific stack is ~350 MB,
# over the 250 MB limit for zip-based Lambda deployments.
FROM public.ecr.aws/lambda/python:3.10

# Set automatically by `docker build --platform`: amd64 or arm64.
ARG TARGETARCH

# libsndfile: needed by the soundfile package (its arm64 wheel doesn't bundle it).
# tar/xz: to unpack the static ffmpeg build below, used by pydub to decode mp3/m4a/ogg etc.
RUN yum install -y libsndfile tar xz && yum clean all && rm -rf /var/cache/yum
ADD https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-${TARGETARCH}-static.tar.xz /tmp/ffmpeg.tar.xz
RUN tar -xf /tmp/ffmpeg.tar.xz -C /tmp && \
    mv /tmp/ffmpeg-*-static/ffmpeg /tmp/ffmpeg-*-static/ffprobe /usr/local/bin/ && \
    rm -rf /tmp/ffmpeg*

# All dependencies ship prebuilt wheels, so no compilers are needed.
COPY requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r requirements.txt

# numba caches compiled functions; Lambda's filesystem is read-only except /tmp.
ENV NUMBA_CACHE_DIR=/tmp

COPY lambda_function.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
