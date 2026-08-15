# UEH-DS — Statistics / Econometrics / ML workbench (Streamlit)
#
# This image is heavy by nature: torch (CPU), xgboost, lightgbm, catboost,
# shap, umap-learn and prophet (which needs a compiled CmdStan backend) are
# all real dependencies of the app, not optional extras. Expect a multi-
# minute build and an image in the multi-GB range.
FROM python:3.11-slim

# - build-essential/g++/make: needed to compile CmdStan (Prophet's Stan backend)
# - libgomp1: OpenMP runtime required by the prebuilt XGBoost/LightGBM wheels
# - curl: used by the container HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        g++ \
        make \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (separate layer so `docker build` only
# re-installs packages when requirements.txt actually changes).
COPY requirements.txt .
# CPU-only torch first, from the CPU wheel index — installing it via the
# default PyPI index (as the plain `torch>=2.0` line in requirements.txt
# would do on its own) pulls a multi-GB CUDA build this app never uses.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Pre-install CmdStan (Prophet's Stan backend) at build time, so the compiled
# binaries are baked into the image — containers don't need a compiler or
# internet access at runtime just to fit a Prophet model.
RUN python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", \
    "--server.port=8501", \
    "--server.address=0.0.0.0", \
    "--server.headless=true"]
