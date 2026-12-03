# Devcontainer target: Ubuntu 24.04, CUDA 13.4, PyTorch 2.15 -- kept in step
# with the WAFT and depthsplat devcontainers.
FROM nvidia/cuda:13.4.3-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

ENV CONDA_DIR=/opt/conda
ENV PATH=${CONDA_DIR}/bin:${PATH}
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
	locales \
	curl \
	ca-certificates \
	bzip2 \
	libgl1 \
	libglib2.0-0t64 \
	libsm6 \
	libxext6 \
	libxrender1 \
	&& locale-gen en_US.UTF-8 \
	&& update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
	&& rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/miniconda.sh \
	&& bash /tmp/miniconda.sh -b -p ${CONDA_DIR} \
	&& rm -f /tmp/miniconda.sh \
	&& conda config --system --set auto_update_conda false \
	&& conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
	&& conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
	&& conda install -y -n base pip \
	&& conda clean -afy

# Python 3.12: torch 2.15.0+cu134 ships no cp310 wheel (cp311 is the oldest).
RUN conda create -y -n moge3 python=3.12 \
	&& conda clean -afy

# torch/torchvision/xformers come from the cu134 index, never PyPI. PyPI's
# torch==2.15.0 is the CUDA 13.2 build under the same version string, so
# --index-url, not --extra-index-url, or pip would be free to pick it.
# The cu134 index has exactly one pair: torch 2.15.0 and torchvision 0.29.2.
# xformers 0.0.36 is a pure-Python wheel on that index (same pin as WAFT).
RUN conda run -n moge3 pip install --no-cache-dir --upgrade pip \
	&& conda run -n moge3 pip install --no-cache-dir \
		torch==2.15.0 torchvision==0.29.2 xformers==0.0.36 \
		--index-url https://download.pytorch.org/whl/cu134

COPY host_groups /


