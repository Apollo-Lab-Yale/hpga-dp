FROM nvidia/cuda:11.8.0-base-ubuntu20.04

RUN apt update && \
    DEBIAN_FRONTEND=noninteractive apt install --yes --no-install-recommends \
        build-essential \
        cmake \
        ffmpeg \
        git \
        python-is-python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        && \
    rm -rf /var/lib/apt/lists/*

# Create and activate a virtual environment
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY docker/requirements.txt requirements.txt

# Upgrade pip and install requirements within the virtual environment
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir setuptools>=61.0.0 && \
    python3 -m pip install --no-cache-dir --upgrade --requirement requirements.txt --find-links https://data.pyg.org/whl/torch-2.2.1+cu118.html --extra-index-url https://download.pytorch.org/whl/cu118

COPY docker/ext_packages /docker/ext_packages
RUN python3 /docker/ext_packages/install_upstream_python_packages.py

# To force reinstall gatr
#RUN apt update 

COPY . /gatr/
RUN python3 -m pip install --no-cache-dir /gatr && rm -rf /gatr