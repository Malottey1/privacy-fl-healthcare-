# debug_smpc.py
import numpy as np
from privacy.smpc import client_mask, secure_aggregate

def debug_mask_cancellation():
    print("🔍 Debugging Mask Cancellation")
    print("=" * 40)
    
    # Simple test case
    original = np.ones((2, 2), dtype=np.float32)
    print(f"Original:\n{original}")
    
    # Test with 2 clients
    total_clients = 2
    shared_secret = "test-secret"
    round_id = 1
    
    # Get masks for both clients
    masks_client0 = []
    masks_client1 = []
    
    for client_rank in range(total_clients):
        coefficient = 1 if client_rank < total_clients - 1 else -(total_clients - 1)
        print(f"Client {client_rank} coefficient: {coefficient}")
        
        base_seed = f"{shared_secret}|round={round_id}"
        mask_seed = f"{base_seed}|w=0|client={client_rank}"
        
        # Generate the mask directly
        import hashlib
        h = hashlib.sha256(mask_seed.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "little", signed=False))
        mask = rng.standard_normal(4).reshape((2, 2)).astype(np.float32)
        
        if client_rank == 0:
            masks_client0 = coefficient * mask
        else:
            masks_client1 = coefficient * mask
            
        print(f"Client {client_rank} mask:\n{mask}")
        print(f"Client {client_rank} scaled mask (coefficient {coefficient}):\n{coefficient * mask}")
    
    # Check if masks cancel
    total_mask = masks_client0 + masks_client1
    print(f"\nMask client 0:\n{masks_client0}")
    print(f"Mask client 1:\n{masks_client1}")
    print(f"Total mask (should be zero):\n{total_mask}")
    print(f"Masks cancel: {np.allclose(total_mask, 0, atol=1e-6)}")
    
    # Now test the actual client_mask function
    print("\n" + "="*40)
    print("Testing client_mask function:")
    
    masked0 = client_mask([original], round_id, 0, total_clients, shared_secret)[0]
    masked1 = client_mask([original], round_id, 1, total_clients, shared_secret)[0]
    
    print(f"Client 0 masked:\n{masked0}")
    print(f"Client 1 masked:\n{masked1}")
    
    aggregated = secure_aggregate([[masked0], [masked1]], total_clients, round_id, shared_secret)[0]
    print(f"Aggregated:\n{aggregated}")
    print(f"Expected (2 * original):\n{2 * original}")
    print(f"Matches: {np.allclose(aggregated, 2 * original, atol=1e-6)}")

if __name__ == "__main__":
    debug_mask_cancellation()