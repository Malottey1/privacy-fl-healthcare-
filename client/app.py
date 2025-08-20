import warnings
warnings.filterwarnings("ignore")

from typing import Dict, List, Tuple, cast
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F

import flwr as fl
from flwr.common import Context
from medmnist import PneumoniaMNIST
from torchvision import transforms

# Import our privacy utilities
from privacy.dp import attach_privacy_engine, compute_epsilon
from privacy.smpc import client_mask

# Configuration
DEVICE = "cpu"  # Keeps it accessible
SHARED_SECRET = os.getenv("SMPC_SHARED_SECRET", "healthcare-secret-key")
DATA_DIR = "./data"

# Define a more powerful model for images (a simple CNN)
class PneumoniaCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_dataloaders(client_id: int, num_clients: int):
    """Load PneumoniaMNIST and split it into non-IID shards for each client."""
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[.5], std=[.5])
    ])

    train_dataset = PneumoniaMNIST(split='train', transform=data_transform, download=True, root=DATA_DIR)
    test_dataset = PneumoniaMNIST(split='test', transform=data_transform, download=True, root=DATA_DIR)

    # Create a non-IID split by sorting by label and taking chunks
    # This simulates different hospitals having different patient demographics
    labels = np.array([train_dataset[i][1] for i in range(len(train_dataset))])
    sorted_indices = np.argsort(labels)
    shards = np.array_split(sorted_indices, num_clients)

    client_train_indices = shards[client_id]
    client_test_indices = list(range(len(test_dataset)))  # For demo, all clients use full test set

    train_loader = DataLoader(Subset(train_dataset, client_train_indices), batch_size=64, shuffle=True)
    test_loader = DataLoader(Subset(test_dataset, client_test_indices), batch_size=256)

    return train_loader, test_loader

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid: str, total_clients: int):
        self.cid = cid
        self.total_clients = total_clients
        self.model = PneumoniaCNN().to(DEVICE)
        self.trainloader, self.testloader = get_dataloaders(client_id=int(cid), num_clients=total_clients)
        self.privacy_engine = None
        self.dp_epsilon = float("nan")

    def get_parameters(self, config: Dict[str, str]):
        return [val.detach().cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        state_dict = self.model.state_dict()
        for (k, _), v in zip(state_dict.items(), parameters):
            state_dict[k] = torch.tensor(v, dtype=state_dict[k].dtype)
        self.model.load_state_dict(state_dict)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]):
        round_id = int(config.get("server_round", 1))
        self.set_parameters(parameters)

        # --- DP Setup ---
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.privacy_engine, optimizer, dp_loader = attach_privacy_engine(
            self.model, optimizer, self.trainloader,
            noise_multiplier=float(config.get("dp_noise", 0.7)),
            max_grad_norm=float(config.get("dp_clip", 1.0)),
            target_delta=1e-5,
        )

        # --- Training Loop ---
        self.model.train()
        epochs = int(config.get("local_epochs", 1))
        for epoch in range(epochs):
            for xb, yb in dp_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE).squeeze().long()
                optimizer.zero_grad()
                out = self.model(xb)
                loss = F.cross_entropy(out, yb)
                loss.backward()
                optimizer.step()

        # Track privacy spending
        self.dp_epsilon = compute_epsilon(self.privacy_engine, steps=len(dp_loader) * epochs)

        # --- Secure Aggregation Masking ---
        params = self.get_parameters({})
        masked_params = client_mask(params, round_id=round_id, client_rank=int(self.cid),
                                    total_clients=self.total_clients, shared_secret=SHARED_SECRET)

        return masked_params, len(self.trainloader.dataset), {
            "dp_epsilon": float(self.dp_epsilon),
            "client_id": self.cid,
            "train_samples": len(self.trainloader.dataset),
            "train_loss": loss.item(),
        }

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]):
        self.set_parameters(parameters)
        self.model.eval()
        correct, total, loss_sum = 0, 0, 0.0

        with torch.no_grad():
            for xb, yb in self.testloader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE).squeeze().long()
                out = self.model(xb)
                loss_sum += F.cross_entropy(out, yb, reduction='sum').item()
                pred = out.argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)

        accuracy = correct / total
        avg_loss = loss_sum / total

        return avg_loss, total, {"accuracy": accuracy, "dp_epsilon": float(self.dp_epsilon)}

def client_fn(context: Context):
    """Create a client instance based on the context provided by the SuperNode."""
    cid = str(context.node_config.node_id)
    total_clients = context.run_config.num_nodes
    return FlowerClient(cid, total_clients)

# Create the ClientApp
app = fl.client.ClientApp(client_fn=client_fn)