"""
Test script for ImageNet experiment configuration.
This script tests the ImageNet setup before adding it to the main experiment suite.
"""

import os
import sys
import torch
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from cat.experimental_design.config.imagenet import imagenet_config
from benchmarks import run_experiment


def test_imagenet_setup():
    """Test ImageNet dataset loading and basic model functionality."""
    print("Testing ImageNet dataset setup...")
    
    # Test data loading
    try:
        train_loader, val_loader, val_labels = imagenet_config.get_data_loader(batch_size=64)
        print(f"✓ Dataset loaded successfully")
        print(f"  - Training batches: {len(train_loader)}")
        print(f"  - Validation batches: {len(val_loader)}")
        print(f"  - Validation labels shape: {val_labels.shape}")
        
        # Test a single batch
        for batch in train_loader:
            data, target = batch
            print(f"  - Batch shape: {data.shape}, {target.shape}")
            print(f"  - Data range: [{data.min():.3f}, {data.max():.3f}]")
            break
            
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        return False
    
    # Test model creation
    try:
        model = imagenet_config.model_variant['model_fn']()
        print(f"✓ Model created successfully")
        print(f"  - Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            test_input = torch.randn(2, 3, 224, 224)  # Small batch for testing
            output = model(test_input)
            print(f"  - Forward pass successful: {output.shape}")
            
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False
    
    print("✓ All tests passed!")
    return True


def run_quick_imagenet_test():
    """Run a quick ImageNet experiment with minimal configuration."""
    print("Running quick ImageNet experiment...")
    
    # Run a single experiment with reduced configuration
    try:
        experiment_paths = run_experiment(
            config_name='imagenet_test',
            old_config=imagenet_config,
            base_save_dir="tmp/imagenet_test"
        )
        print(f"✓ Experiment completed successfully")
        print(f"  - Results saved to: {experiment_paths[0] if experiment_paths else 'No paths returned'}")
        return True
        
    except Exception as e:
        print(f"✗ Experiment failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("ImageNet Configuration Test")
    print("=" * 50)
    
    # Test basic setup
    if not test_imagenet_setup():
        print("Basic setup test failed. Aborting.")
        sys.exit(1)
    
    print("\n" + "=" * 50)
    
    # Ask user if they want to run the full test
    response = input("Run a quick ImageNet experiment? (y/N): ").strip().lower()
    if response in ['y', 'yes']:
        if run_quick_imagenet_test():
            print("\n✓ ImageNet configuration is ready for use!")
        else:
            print("\n✗ ImageNet experiment test failed.")
            sys.exit(1)
    else:
        print("\n✓ ImageNet configuration appears ready. Run full experiments when ready.")