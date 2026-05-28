FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src

RUN pip install --upgrade pip && \
    pip install "torchdiffeq>=0.2.3" "numpy>=1.24" && \
    pip install -e . --no-deps

COPY configs ./configs
COPY tests ./tests
COPY scripts ./scripts

ENTRYPOINT ["physmel"]
CMD ["--help"]
