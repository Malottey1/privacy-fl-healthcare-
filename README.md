# 🏥 Privacy-Preserving Federated Learning for Healthcare

A complete, containerized demonstration of Federated Learning applied to medical imaging (pneumonia detection in chest X-rays) with advanced privacy protections including **Differential Privacy** and **Secure Aggregation**.

## ✨ Features

- **Real Medical Data**: Uses the [PneumoniaMNIST](https://medmnist.com/) dataset of chest X-rays
- **Privacy-Preserving FL**: Implements two layers of privacy protection:
  - **Differential Privacy (DP)**: Adds calibrated noise during client training to prevent data leakage
  - **Secure Aggregation**: Uses cryptographic masking so the server never sees individual client updates
- **Modern Architecture**: Built with Flower 1.19+ using the SuperNode/SuperLink deployment model
- **Live Dashboard**: Real-time monitoring with Streamlit showing accuracy and privacy metrics
- **Production-Ready**: Fully containerized with Docker for easy deployment

## 🏗️ Architecture

```mermaid
graph TD
    D[Dashboard] -->|Monitors| S[Server]
    S -->|Coordinates| L[SuperLink]
    L -->|Orchestrates| C1[Client 1]
    L -->|Orchestrates| C2[Client 2]
    C1 -->|Trains on| Data1[Hospital 1 Data]
    C2 -->|Trains on| Data2[Hospital 2 Data]