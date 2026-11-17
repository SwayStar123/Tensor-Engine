# The demos' image for vast.ai (README.md here): the release container's base image and pinned requirements; the code
# is cloned on the instance, so every run records its commit. Build context: experiments/release/slurm.
# 25.06-py3; the manifest list holds amd64 and arm64 images (experiments/release/slurm/release.def)
FROM nvcr.io/nvidia/pytorch@sha256:025d9b102b5436d4af8af58f12c6a46b7e5d16f19543b1d2cc4446bf2650b4f1

COPY requirements.txt /opt/requirements.txt
# pip may not replace the image's torch or numpy; -c adds to the image's PIP_CONSTRAINT instead of replacing it
RUN python -c 'import numpy, torch; print(f"torch=={torch.__version__}\nnumpy=={numpy.__version__}")' > /tmp/constraints.txt \
    && python -m pip install --only-binary :all: -c /tmp/constraints.txt -r /opt/requirements.txt

ENV RELEASE_ROOT=/workspace/demos \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /opt/tensor-engine
