import torch
import numpy as np


def demonstrate_tensor_creation():
    """Demonstrate different ways to create PyTorch tensors."""
    
    print("=== Creating Tensors ===\n")
    
    # From Python lists
    list_tensor = torch.tensor([1, 2, 3, 4, 5])
    print(f"From list: {list_tensor}")
    print(f"Shape: {list_tensor.shape}, Dtype: {list_tensor.dtype}\n")
    
    # From NumPy arrays
    numpy_array = np.array([[1, 2, 3], [4, 5, 6]])
    numpy_tensor = torch.from_numpy(numpy_array)
    print(f"From NumPy: \n{numpy_tensor}\n")
    
    # Initialize with specific values
    zeros = torch.zeros(2, 3)
    ones = torch.ones(3, 4)
    identity = torch.eye(3)
    print(f"Zeros (2x3): \n{zeros}\n")
    print(f"Identity (3x3): \n{identity}\n")
    
    # Random initialization
    random_normal = torch.randn(2, 3)  # Normal distribution
    random_uniform = torch.rand(2, 3)   # Uniform [0, 1)
    print(f"Random normal: \n{random_normal}\n")
    
    # Range of values
    range_tensor = torch.arange(0, 10, 2)  # Start, end, step
    linspace_tensor = torch.linspace(0, 1, 5)  # Start, end, num_points
    print(f"Range: {range_tensor}")
    print(f"Linspace: {linspace_tensor}\n")
    
    # Create with same shape as another tensor
    template = torch.randn(3, 4)
    same_shape = torch.zeros_like(template)
    print(f"Same shape as template: {same_shape.shape}")


def main():
    """Main function to run the tensor creation demonstration."""
    print("PyTorch Tensor Creation Tutorial")
    print("=" * 50)
    print()
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    demonstrate_tensor_creation()
    
    print("\n" + "=" * 50)
    print("Tutorial complete!")


if __name__ == "__main__":
    main()