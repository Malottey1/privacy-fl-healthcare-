# privacy/smpc.py
"""
Secure Multi-Party Computation (SMPC) style secure aggregation implementation.
FIXED: All clients use the same base mask with different coefficients.
"""

import hashlib
import numpy as np
from typing import List, Sequence
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _prng_mask(shape: Sequence[int], seed: str) -> np.ndarray:
    """
    Generate a deterministic pseudo-random mask from a seed.
    """
    try:
        h = hashlib.sha256(seed.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little", signed=False))
        return rng.standard_normal(np.prod(shape)).reshape(shape).astype(np.float32)
    except Exception as e:
        logger.error(f"Error generating PRNG mask: {e}")
        raise

def client_mask(params: List[np.ndarray], round_id: int, client_rank: int, 
                total_clients: int, shared_secret: str) -> List[np.ndarray]:
    """
    Apply secure aggregation masks to client parameters.
    
    FIXED: All clients use the SAME base mask with different coefficients.
    """
    if total_clients <= 0:
        raise ValueError("total_clients must be positive")
    
    if client_rank < 0 or client_rank >= total_clients:
        raise ValueError(f"client_rank must be between 0 and {total_clients-1}")
    
    try:
        base_seed = f"{shared_secret}|round={round_id}"
        
        # Proper coefficients that sum to zero
        coefficient = 1 if client_rank < total_clients - 1 else -(total_clients - 1)
        
        masked_params = []
        
        for w_idx, w in enumerate(params):
            # FIXED: Use the SAME seed for all clients (remove client_rank from seed)
            mask_seed = f"{base_seed}|w={w_idx}"  # Same for all clients!
            mask = _prng_mask(w.shape, mask_seed)
            masked_param = w + coefficient * mask
            masked_params.append(masked_param)
        
        logger.info(f"Client {client_rank}: coefficient {coefficient}")
        return masked_params
    
    except Exception as e:
        logger.error(f"Error in client_mask for client {client_rank}: {e}")
        raise

def secure_aggregate(masked_params_list: List[List[np.ndarray]], total_clients: int, 
                    round_id: int, shared_secret: str) -> List[np.ndarray]:
    """
    Aggregate masked client parameters securely.
    """
    if not masked_params_list:
        raise ValueError("No masked parameters provided for aggregation")
    
    try:
        # Just sum the masked parameters - the masks will cancel out
        summed = [np.zeros_like(w) for w in masked_params_list[0]]
        
        for client_params in masked_params_list:
            for i, w in enumerate(client_params):
                summed[i] += w
        
        logger.info(f"Aggregated parameters from {len(masked_params_list)} clients")
        return summed  # Return the sum, not the average
    
    except Exception as e:
        logger.error(f"Error in secure_aggregate: {e}")
        raise

def demo_secure_aggregation():
    """
    CORRECTED demonstration with proper mask cancellation.
    """
    print("🔒 Secure Aggregation Demo (FIXED - Same Base Mask)")
    print("=" * 50)
    
    # Test with different numbers of clients
    for total_clients in [2, 3, 4]:
        print(f"\nTesting with {total_clients} clients:")
        print("-" * 30)
        
        simple_params = [np.ones((2, 2), dtype=np.float32)]
        shared_secret = "demo-secret"
        round_id = 1
        
        print(f"Original: {simple_params[0].flatten()}")
        
        masked_params = []
        for client_rank in range(total_clients):
            masked = client_mask(simple_params, round_id, client_rank, total_clients, shared_secret)
            masked_params.append(masked)
        
        aggregated = secure_aggregate(masked_params, total_clients, round_id, shared_secret)
        
        # Since we're summing N copies of the original (each client has original + mask),
        # the result should be N * original (because masks cancel)
        expected = [param * total_clients for param in simple_params]
        
        match = np.allclose(expected[0], aggregated[0], atol=1e-6)
        print(f"Expected sum: {expected[0].flatten()}")
        print(f"Aggregated:   {aggregated[0].flatten()}")
        print(f"Matches expected: {match}")
        
        if not match:
            print(f"Difference: {aggregated[0].flatten() - expected[0].flatten()}")
    
    print("\n✅ Demo completed!")

if __name__ == "__main__":
    demo_secure_aggregation()