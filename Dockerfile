# Base image: AMD's PyTorch image. AMD lists the Ryzen AI Max+ 395 / Radeon 8060S (gfx1151)
# as supported on ROCm 7.2.x + PyTorch 2.9.x. Pin a specific tag once you have one that works:
#   set BASE_IMAGE=rocm/pytorch:<tag> in .env
ARG BASE_IMAGE=rocm/pytorch:latest
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/hf-cache \
    SQUIRREL_DATA=/data

WORKDIR /app

# Deliberately does NOT install torch/torchvision: those come from the base image.
# Fail the build early if the interpreter can't see the base image's torch.
RUN python3 -c "import torch, torchvision; print('torch', torch.__version__, 'hip', torch.version.hip)"

# Pin the base image's GPU builds so pip can never swap in a CPU-only torch while resolving
# other packages (a silent CPU fallback is the classic failure on this hardware).
RUN python3 -m pip freeze | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton-rocm)==' \
    > /tmp/torch-constraints.txt; cat /tmp/torch-constraints.txt

COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -c /tmp/torch-constraints.txt -r requirements.txt \
 && python3 -m pip install --no-cache-dir --no-deps wildlife-datasets

COPY squirrelid.py fetch_dataset.py extract_frames.py featuretest.py webapp.py stories.py ui.html ./

ENTRYPOINT ["python3", "/app/squirrelid.py"]
