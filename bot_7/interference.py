import torch

def attempt_model_load(file_path):
    try:
        # Method 1: Standard load
        print("Attempting standard torch.load():")
        model = torch.load(file_path)
        print(f"Loaded successfully. Type: {type(model)}")
        return model
    except Exception as e1:
        print(f"Standard load failed: {e1}")
        
    try:
        # Method 2: Load with CPU mapping
        print("\nAttempting torch.load() with CPU mapping:")
        model = torch.load(file_path, map_location=torch.device('cpu'))
        print(f"Loaded successfully. Type: {type(model)}")
        return model
    except Exception as e2:
        print(f"CPU mapping load failed: {e2}")
    
    return None

file_path = r'D:\Bot_7\saved_model.pth'
result = attempt_model_load(file_path)