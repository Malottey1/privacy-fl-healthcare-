from typing import List, Tuple, Dict, Optional
import numpy as np
import flwr as fl
from flwr.server import ServerApp, Context
from flwr.common import Parameters, FitRes, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg

from privacy.smpc import secure_aggregate

# Configuration
ROUNDS = 10
LOCAL_EPOCHS = 1
DP_NOISE = 0.7
DP_CLIP = 1.0
MIN_CLIENTS = 2

class SecAggFedAvg(FedAvg):
    """Custom strategy that implements secure aggregation using canceling masks."""

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, fl.common.Scalar]]:
        if not results:
            return None, {}

        # Extract the masked parameters from each client
        masked_params_list = [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results]
        num_clients = len(results)

        # This is where the magic happens: the masks cancel out upon summation
        aggregated_ndarrays = secure_aggregate(
            masked_params_list,
            total_clients=num_clients,
            round_id=server_round,
            shared_secret="healthcare-secret-key"  # Must match client secret!
        )

        # Collect metrics from clients
        metrics_aggregated = {}
        if all(fit_res.num_examples > 0 for _, fit_res in results):
            # Aggregate privacy metrics
            epsilons = []
            accuracies = []
            for _, fit_res in results:
                eps = fit_res.metrics.get("dp_epsilon")
                acc = fit_res.metrics.get("accuracy")
                if isinstance(eps, (int, float)):
                    epsilons.append(float(eps))
                if isinstance(acc, (int, float)):
                    accuracies.append(float(acc))

            if epsilons:
                metrics_aggregated["dp_epsilon_avg"] = float(np.nanmean(epsilons))
            if accuracies:
                metrics_aggregated["accuracy_avg"] = float(np.nanmean(accuracies))

        return ndarrays_to_parameters(aggregated_ndarrays), metrics_aggregated

# Create the ServerApp
app = ServerApp()

@app.main()
def main(ctx: Context):
    """Run the federated learning simulation."""
    strategy = SecAggFedAvg(
        fraction_fit=1.0,      # Sample 100% of available clients for training
        fraction_evaluate=0.5, # Sample 50% of available clients for evaluation
        min_fit_clients=MIN_CLIENTS,
        min_evaluate_clients=MIN_CLIENTS,
        min_available_clients=MIN_CLIENTS,
        evaluate_metrics_aggregation_fn=lambda metrics: metrics[0], # Just take the first eval result for simplicity
        on_fit_config_fn=lambda server_round: {
            "server_round": server_round,
            "local_epochs": LOCAL_EPOCHS,
            "dp_noise": DP_NOISE,
            "dp_clip": DP_CLIP,
        },
    )

    # Run the simulation
    hist = ctx.run(
        strategy=strategy,
        num_rounds=ROUNDS,
    )

    print("Training completed!")
    print(f"Final round accuracy: {hist.metrics_distributed_fit['accuracy_avg'][-1][1] if hist.metrics_distributed_fit else 'N/A'}")
    return {}