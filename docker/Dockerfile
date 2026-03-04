FROM nvidia/cuda:11.8.0-base-ubuntu20.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
        build-essential \
        cmake \
        ffmpeg \
        git \
        python3 \
        python3-venv \
        python3-dev \
        python3-pip \
        && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY docker/requirements.txt /tmp/requirements.txt

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3 -m pip install --no-cache-dir torch==2.2.1+cu118 torchvision==0.17.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118 && \
    python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

# Install GATr from the bundled source
COPY external/geometric-algebra-transformer /tmp/geometric-algebra-transformer
RUN python3 -m pip install --no-cache-dir /tmp/geometric-algebra-transformer && rm -rf /tmp/geometric-algebra-transformer

# Copy project
WORKDIR /workspace/hpga-dp
COPY . /workspace/hpga-dp

CMD ["/bin/bash"]
