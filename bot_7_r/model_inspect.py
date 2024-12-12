import json
import os
from safetensors import safe_open
import torch

def load_config(config_path):
    """
    Load model configuration from JSON file.
    
    Args:
        config_path (str): Path to the config.json file
    
    Returns:
        dict: Model configuration
    """
    with open(config_path, 'r') as f:
        return json.load(f)

def inspect_safetensors_model(model_path, config):
    """
    Comprehensively inspect a SafeTensors model file.
    
    Args:
        model_path (str): Path to the SafeTensors model file
        config (dict): Model configuration
    
    Returns:
        dict: Detailed model inspection information
    """
    # Verify file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Open the SafeTensors file
    with safe_open(model_path, framework="pt", device="cpu") as f:
        # Get all keys (tensor names)
        keys = f.keys()
        
        # Collect detailed information about tensors
        layer_info = {}
        total_parameters = 0
        total_size_bytes = 0
        layer_types = {}
        
        for key in keys:
            # Load the tensor
            tensor = f.get_tensor(key)
            
            # Determine layer type
            layer_type = 'unknown'
            if 'weight' in key or 'bias' in key:
                if 'embed' in key.lower():
                    layer_type = 'Embedding'
                elif 'attn' in key.lower() or 'qkv' in key.lower():
                    layer_type = 'Attention'
                elif 'mlp' in key.lower() or 'fc' in key.lower():
                    layer_type = 'Feed-Forward'
                elif 'norm' in key.lower():
                    layer_type = 'Layer Normalization'
            
            # Count layer types
            if layer_type not in layer_types:
                layer_types[layer_type] = 0
            layer_types[layer_type] += 1
            
            # Collect layer information
            layer_info[key] = {
                'shape': list(tensor.shape),
                'dtype': str(tensor.dtype),
                'layer_type': layer_type,
                'parameter_count': tensor.numel()
            }
            
            # Accumulate parameter and size information
            total_parameters += tensor.numel()
            total_size_bytes += tensor.element_size() * tensor.numel()
        
        return {
            'total_parameters': total_parameters,
            'total_size_mb': total_size_bytes / (1024 * 1024),
            'layer_count': len(keys),
            'layer_types': layer_types,
            'layer_details': layer_info,
            'config_comparison': {
                'configured_hidden_size': config.get('hidden_size'),
                'configured_vocab_size': config.get('vocab_size'),
                'configured_num_layers': config.get('num_layers'),
                'configured_num_heads': config.get('num_heads'),
                'configured_intermediate_size': config.get('intermediate_size')
            }
        }

def compare_models(model_path1, model_path2, config_path):
    """
    Compare two SafeTensors models.
    
    Args:
        model_path1 (str): Path to the first model
        model_path2 (str): Path to the second model
        config_path (str): Path to the configuration file
    """
    # Load configuration
    config = load_config(config_path)
    
    print("🔍 Model 1 Inspection:")
    model1_info = inspect_safetensors_model(model_path1, config)
    print_model_details(model1_info)
    
    print("\n🔍 Model 2 Inspection:")
    model2_info = inspect_safetensors_model(model_path2, config)
    print_model_details(model2_info)
    
    print("\n📊 Comparative Analysis:")
    print(f"Parameter Difference: {abs(model1_info['total_parameters'] - model2_info['total_parameters']):,}")
    print(f"Size Difference: {abs(model1_info['total_size_mb'] - model2_info['total_size_mb']):.2f} MB")

def print_model_details(model_info):
    """
    Detailed model information printer.
    
    Args:
        model_info (dict): Model inspection information
    """
    print(f"Total Parameters: {model_info['total_parameters']:,}")
    print(f"Total Size: {model_info['total_size_mb']:.2f} MB")
    print(f"Number of Layers: {model_info['layer_count']}")
    
    # Layer Types
    print("\n📦 Layer Types:")
    for layer_type, count in model_info['layer_types'].items():
        print(f"{layer_type}: {count}")
    
    # Configuration Comparison
    print("\n🏗️ Configuration Comparison:")
    config_comparison = model_info['config_comparison']
    for key, value in config_comparison.items():
        print(f"{key}: {value}")

# Example usage
if __name__ == "__main__":
    # Paths to files
    model_path1 = r"D:\Bot_7_r\model-00001-of-00002.safetensors"
    model_path2 = r"D:\Bot_7_r\model-00002-of-00002.safetensors"
    config_path = r"D:\Bot_7_r\config.json"
    
    compare_models(model_path1, model_path2, config_path)