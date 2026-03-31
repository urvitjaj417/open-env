# BUG FIX #17: Using `latest` tags for base images causes non-reproducible
# builds. Pin to a specific version so docker build always produces the same
# image regardless of when it runs.
FROM python:3.11-slim

# Non-root user for HF Spaces compatibility
# BUG FIX #18: HF Spaces runs containers as a non-root user by default.
# If you install packages as root and then switch users, permission errors
# can occur on startup. Create the user early and install as that user.
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies as root (into system site-packages)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY models.py tasks.py env.py app.py openenv.yaml baseline.py ./

# Switch to non-root user
USER appuser

# HF Spaces expects the app to listen on port 7860
EXPOSE 7860

# BUG FIX #19: Using `uvicorn app:app` without --host 0.0.0.0 binds to
# localhost only — the container will be unreachable from outside.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
