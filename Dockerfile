# ProtQC — GPU-accelerated protein design verification
#
# Build:  docker build -t protqc .
# Run:    docker run --gpus all protqc analyze protein.pdb
#
# Base: condaforge/miniforge3 (conda-forge default channel, small footprint)
# CUDA: OpenMM auto-detects GPU via CUDA toolkit from conda

FROM condaforge/miniforge3:latest AS base

LABEL maintainer="Ömür Koray Güzel"
LABEL description="ProtQC: physics-based verification of AI-generated protein designs"

# Avoid interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# System dependencies for fpocket compilation and FreeSASA
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create conda environment with Python 3.11 and all scientific deps
# OpenMM from conda-forge includes CUDA support automatically
RUN conda create -n protqc python=3.11 -y && \
    conda run -n protqc conda install -y -c conda-forge \
        openmm>=8.1 \
        cudatoolkit \
        mdtraj>=1.10 \
        fpocket \
        numpy>=1.26 \
        scipy>=1.13 \
        pyyaml>=6.0 \
        pandas>=2.2 \
        matplotlib>=3.9 \
        seaborn>=0.13 \
        scikit-learn>=1.5 \
        biopython>=1.84 \
        tqdm>=4.66 \
        requests>=2.32 \
        pip \
    && conda clean -afy

# Activate environment by default
ENV PATH="/opt/conda/envs/protqc/bin:$PATH"
ENV CONDA_DEFAULT_ENV=protqc
SHELL ["conda", "run", "-n", "protqc", "/bin/bash", "-c"]

# Copy project
WORKDIR /app
COPY . /app

# Install ProtQC with all dependencies (pip-only: freesasa, litellm, etc.)
RUN pip install --no-cache-dir -e ".[all,dev]"

# Verify installation
RUN python -c "import protqc; print(f'ProtQC {protqc.__version__}')" && \
    python -c "import openmm; print(f'OpenMM {openmm.__version__}')" && \
    python -c "import mdtraj; print(f'MDTraj {mdtraj.__version__}')" && \
    which fpocket && echo "fpocket: OK"

# Default: show help
ENTRYPOINT ["protqc"]
CMD ["--help"]
