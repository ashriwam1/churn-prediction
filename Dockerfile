# ============================================================
# FILE: Dockerfile
# PURPOSE: Containerize the FastAPI app for deployment
# PHASE: 7 - MLOps & Docker
#
# WHAT IS DOCKER?
# Docker packages your app + all its dependencies into a
# "container" — a lightweight, portable unit that runs
# identically on any machine (your laptop, AWS, GCP, etc.)
#
# WHY DOCKER IN ML?
# "It works on my machine" is the #1 ML deployment problem.
# Docker solves this by making the environment reproducible.
#
# INTERVIEW: 'I containerized the FastAPI prediction service
# using Docker. This means the model can be deployed to any
# cloud platform without environment issues. The Dockerfile
# defines the exact Python version, dependencies, and startup
# command — making the deployment fully reproducible.'
# ============================================================

# Base image: slim Python 3.10 (smaller size than full image)
FROM python:3.10-slim

# Set working directory inside container
WORKDIR /app

# WHY copy requirements first?
# Docker caches layers. If requirements.txt hasn't changed,
# it skips reinstalling packages — much faster builds.
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY data/ ./data/

# Expose port 8000 for the API
EXPOSE 8000

# Start command
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
