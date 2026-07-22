import os
import sys
import urllib.request
from insightface.app import FaceAnalysis

def download_file(url: str, dest_path: str):
    """Downloads a file with basic progress display."""
    print(f"Downloading {url} to {dest_path}...")
    
    def report_progress(block_num, block_size, total_size):
        read_so_far = block_num * block_size
        if total_size > 0:
            percent = (read_so_far * 100) / total_size
            sys.stdout.write(f"\rProgress: {percent:.1f}%")
            sys.stdout.flush()
        else:
            sys.stdout.write(f"\rRead {read_so_far} bytes")
            sys.stdout.flush()
            
    urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
    print("\nDownload complete.")

def main():
    models_dir = os.environ.get("MODELS_ROOT", "./models")
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Initialize InsightFace app to trigger auto-download of buffalo_l model zoo
    print("--- 1. Initializing InsightFace buffalo_l models ---")
    try:
        # We specify allowed_modules to load detection and recognition models
        app = FaceAnalysis(
            name="buffalo_l",
            root=models_dir,
            allowed_modules=["detection", "recognition"]
        )
        # Prepare using CPU
        app.prepare(ctx_id=-1)
        print("InsightFace models preloaded successfully.")
    except Exception as e:
        print(f"Error pre-loading InsightFace models: {e}")
        # Note: In some systems, insightface might fail without an active display or other libs,
        # but the ONNX files are downloaded before prep, so downloading is still triggered.
        
    # 2. Download MiniFASNetV2.onnx model for Face Anti-Spoofing
    print("\n--- 2. Downloading MiniFASNetV2.onnx ---")
    liveness_dir = os.path.join(models_dir, "liveness")
    os.makedirs(liveness_dir, exist_ok=True)
    liveness_model_path = os.path.join(liveness_dir, "MiniFASNetV2.onnx")
    
    liveness_url = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
    
    if not os.path.exists(liveness_model_path):
        try:
            download_file(liveness_url, liveness_model_path)
            print("MiniFASNetV2.onnx downloaded successfully.")
        except Exception as e:
            print(f"Failed to download MiniFASNetV2.onnx: {e}")
            sys.exit(1)
    else:
        print("MiniFASNetV2.onnx already exists. Skipping download.")

if __name__ == "__main__":
    main()
