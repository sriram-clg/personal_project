FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl tar && rm -rf /var/lib/apt/lists/*
RUN pip install uv

# Install Cartesia CLI so you can run deploy from inside the container
ENV INSTALL_DIR=/root/.cartesia/bin
RUN mkdir -p "$INSTALL_DIR" \
    && curl -fsSL https://cartesia.sh | INSTALL_DIR="$INSTALL_DIR" sh \
    && ln -sf "$INSTALL_DIR/cartesia" /usr/local/bin/cartesia 2>/dev/null || true
ENV PATH="${INSTALL_DIR}:${PATH}"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

COPY . .
RUN chmod +x /app/deploy-from-docker.sh

EXPOSE 8001

CMD ["uv", "run", "uvicorn", "main:app.fastapi_app", "--host", "0.0.0.0", "--port", "8001"]
