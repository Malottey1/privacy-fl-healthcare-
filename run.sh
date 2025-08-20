#!/bin/bash

# Script to run the Privacy-Preserving Federated Learning Healthcare demo
echo "🏥 Starting Privacy-Preserving FL Healthcare Demo..."
echo "====================================================="

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker and try again."
    exit 1
fi

# Create necessary directories
mkdir -p data metrics

# Build and start all containers
echo "🚀 Building and starting containers..."
docker-compose up --build

echo "====================================================="
echo "✅ Demo is running!"
echo "📊 Dashboard: http://localhost:8501"
echo "🛑 Press Ctrl+C to stop the demo"