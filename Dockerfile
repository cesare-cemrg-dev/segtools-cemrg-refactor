FROM ubuntu:22.04

RUN apt update && apt install -y \
    build-essential \
    cmake \
    git \
    curl \
    unzip \
    wget \
    vim \
    python3-venv \
    python3-dev \
    zlib1g-dev \
    pkg-config \
    libcairo-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create the virtualenv and put it first on PATH so it is the default
# environment for every RUN below *and* for an interactive shell — no manual
# `source .venv/bin/activate` needed once you're in the container.
ENV VIRTUAL_ENV=/app/.venv
RUN python3 -m venv "$VIRTUAL_ENV"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY . /app

# Build tooling baked in; the editable install is left for you to run by hand.
RUN pip install --upgrade pip setuptools wheel

# Editable install with the cairo rendering backend — run this yourself once
# you're inside the container (the venv is already active on PATH):
#     pip install -e '.[rendering]'
# It compiles the six C extensions and pulls in numpy/vtk/scipy/simpleitk/
# pynrrd (+ pycairo from the 'rendering' extra).

CMD ["/bin/bash"]
