FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    curl \
    fd-find \
    git \
    ripgrep \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/xinfer
COPY requirements.txt /opt/xinfer/requirements.txt
RUN pip install --upgrade pip && pip install -r /opt/xinfer/requirements.txt

COPY . /opt/xinfer/xinfer_agent

ENV PYTHONPATH=/opt/xinfer \
    XINFER_CONTAINER_WORKSPACE=/workspace \
    XINFER_CONTAINER_PORT=8099

WORKDIR /workspace
EXPOSE 8099

CMD ["python", "-m", "xinfer_agent.container_agent"]
