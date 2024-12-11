import sys
import platform

def check_library_imports():
    libraries = ['torch', 'torch.nn', 'sentencepiece', 'transformers']
    print("Python Environment Diagnostics:")
    print(f"Python Version: {platform.python_version()}")
    print(f"Python Executable: {sys.executable}")
    print("\nLibrary Import Check:")
    
    for lib in libraries:
        try:
            __import__(lib)
            print(f"✅ {lib}: Successfully imported")
        except ImportError as e:
            print(f"❌ {lib}: Import Failed - {e}")
        except Exception as e:
            print(f"❓ {lib}: Unexpected Error - {e}")

if __name__ == "__main__":
    check_library_imports()