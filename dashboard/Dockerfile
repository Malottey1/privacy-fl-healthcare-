FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the dashboard code
COPY dashboard/app.py .

# Create directories for metrics and data
RUN mkdir -p metrics data

# Expose Streamlit port
EXPOSE 8501

# The command will be provided by docker-compose.yml