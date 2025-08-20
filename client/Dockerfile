FROM python:3.10-slim

WORKDIR /app

# Install system dependencies required for MedMNIST and other libraries
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the client code and privacy utilities
COPY client/app.py .
COPY privacy ./privacy

# Create data directory
RUN mkdir -p data

# The command will be provided by docker-compose.yml