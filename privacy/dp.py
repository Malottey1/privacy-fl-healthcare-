# privacy/dp.py
from typing import Tuple, Optional
import torch
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.data_loader import DPDataLoader

def attach_privacy_engine(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader,
    *,
    noise_multiplier: float = 1.0,
    max_grad_norm: float = 1.0,
    target_delta: float = 1e-5,
) -> Tuple[PrivacyEngine, torch.optim.Optimizer, DPDataLoader]:
    """
    Attach Opacus privacy engine to model/optimizer/dataloader.
    
    Args:
        model: The neural network model
        optimizer: The optimizer
        data_loader: The data loader
        noise_multiplier: DP noise multiplier (σ)
        max_grad_norm: Gradient clipping norm
        target_delta: DP delta parameter
    
    Returns:
        Tuple of (privacy_engine, optimizer, data_loader)
    """
    privacy_engine = PrivacyEngine()
    
    model, optimizer, data_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
    )
    
    # Set target delta for privacy accounting
    privacy_engine.target_delta = target_delta
    
    return privacy_engine, optimizer, data_loader

def compute_epsilon(privacy_engine: PrivacyEngine, steps: int) -> float:
    """
    Compute the privacy budget (ε) spent.
    
    Args:
        privacy_engine: The Opacus privacy engine
        steps: Number of training steps
    
    Returns:
        Privacy epsilon (ε) value
    """
    if privacy_engine is None:
        return float("nan")
    
    try:
        # Get the privacy accountant
        accountant = privacy_engine.accountant
        
        # Compute epsilon based on steps taken
        epsilon = accountant.get_epsilon(delta=privacy_engine.target_delta)
        return epsilon
    except Exception as e:
        print(f"Warning: Could not compute epsilon: {e}")
        return float("nan")

def get_privacy_stats(privacy_engine: PrivacyEngine) -> dict:
    """
    Get comprehensive privacy statistics.
    
    Args:
        privacy_engine: The Opacus privacy engine
    
    Returns:
        Dictionary with privacy metrics
    """
    if privacy_engine is None:
        return {"epsilon": float("nan"), "delta": float("nan")}
    
    try:
        epsilon = privacy_engine.get_epsilon(delta=privacy_engine.target_delta)
        return {
            "epsilon": epsilon,
            "delta": privacy_engine.target_delta,
            "noise_multiplier": privacy_engine.noise_multiplier,
            "max_grad_norm": privacy_engine.max_grad_norm
        }
    except Exception as e:
        print(f"Warning: Could not get privacy stats: {e}")
        return {"epsilon": float("nan"), "delta": float("nan")}