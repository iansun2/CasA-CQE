# Ubuntu 22.04, Python 3.10, CUDA 12.1, PyTorch 2.4.1, spconv 2.3.8. Build from the repository root:
#   docker build -t casa_cqe -f docker/Dockerfile docker/
#   docker run -it --gpus all --ipc=host -v $PWD:/workspace/CasA-CQE -v /path/to/data:/workspace/CasA-CQE/data casa_cqe bash
#   python3 setup.py build_ext --inplace     # once, inside the container
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-pip python-is-python3 \
        build-essential ninja-build git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --upgrade pip setuptools wheel
RUN git config --global --add safe.directory '*'

# torch first, so that spconv and torch-scatter resolve against it
RUN pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
RUN pip install spconv-cu121==2.3.8 \
    && pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

ENV PYTHONPATH=/workspace/CasA-CQE
WORKDIR /workspace/CasA-CQE
CMD ["bash"]
