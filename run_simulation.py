#!/usr/bin/env python3
"""
Simple simulation that doesn't require SuperLink/SuperNode
"""

import warnings
warnings.filterwarnings("ignore")

import flwr as fl
from client.app import FlowerClient
from server.app import SecAggFedAvg
import numpy as np

def client_fn(cid: str):
    """Create a client instance."""
    return FlowerClient(cid, total_clients=2)

def main():
    print("🏥 Starting FL Healthcare Simulation")
    print("=====================================")
    
    # Create strategy
    strategy = SecAggFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        on_fit_config_fn=lambda rnd: {
            "server_round": rnd,
            "local_epochs": 1,
            "dp_noise": 0.7,
            "dp_clip": 1.0,
        },
    )
    
    # Start simulation
    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=2,
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0},
    )

if __name__ == "__main__":
    main()