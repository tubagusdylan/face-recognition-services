import json
import os
import sys
import time
import requests

# Base URL and API Key for testing (sync with docker-compose / .env)
BASE_URL = os.environ.get("TEST_API_URL", "http://localhost:8000")
API_KEY = os.environ.get("TEST_API_KEY", "my_secure_api_key_123")

headers = {
    "X-API-KEY": API_KEY
}

def print_result(name: str, success: bool, detail: str = ""):
    status_str = "\033[92mPASSED\033[0m" if success else "\033[91mFAILED\033[0m"
    print(f"[{status_str}] - {name} {f'({detail})' if detail else ''}")

def test_health_check():
    try:
        r = requests.get(f"{BASE_URL}/health")
        if r.status_code == 200:
            data = r.json()
            if data.get("status") == "healthy" and "uptime" in data:
                print_result("Health Check Endpoint", True, f"Uptime: {data.get('uptime')}")
                return True
        print_result("Health Check Endpoint", False, f"Status code: {r.status_code}")
    except Exception as e:
        print_result("Health Check Endpoint", False, str(e))
    return False

def test_unauthenticated_access():
    try:
        r = requests.post(f"{BASE_URL}/register-face")
        if r.status_code == 401:
            print_result("Unauthenticated Block Check", True, "Successfully blocked unauthorized access")
            return True
        print_result("Unauthenticated Block Check", False, f"Status code: {r.status_code} instead of 401")
    except Exception as e:
        print_result("Unauthenticated Block Check", False, str(e))
    return False

def main():
    print("=== STARTING FACE API INTEGRATION TESTS ===")
    print(f"Target Service URL: {BASE_URL}")
    print("------------------------------------------")
    
    # 1. Health check
    health_ok = test_health_check()
    
    # 2. Block check
    auth_ok = test_unauthenticated_access()
    
    print("------------------------------------------")
    print("=== Note on functional tests ===")
    print("To test /register-face and /verify-face, please provide 5 face image files.")
    print("Example execution for registration and verification:")
    print("  python test_api.py --register face1.jpg face2.jpg face3.jpg face4.jpg face5.jpg")
    print("  python test_api.py --verify current.jpg '<embedding-json-array>'")
    print("------------------------------------------")

    # If parameters are passed, run them
    args = sys.argv[1:]
    if len(args) > 0:
        if args[0] == "--register":
            if len(args[1:]) != 5:
                print("\033[91mError: Exactly 5 image files are required for registration test.\033[0m")
                sys.exit(1)
            files_to_upload = []
            opened_files = []
            try:
                for idx, path in enumerate(args[1:]):
                    if not os.path.exists(path):
                        print(f"\033[91mError: File not found: {path}\033[0m")
                        sys.exit(1)
                    f = open(path, 'rb')
                    opened_files.append(f)
                    files_to_upload.append(('files', (os.path.basename(path), f, 'image/jpeg')))
                
                print("Sending registration request with 5 files...")
                start_t = time.time()
                r = requests.post(f"{BASE_URL}/register-face", headers=headers, files=files_to_upload)
                duration = (time.time() - start_t) * 1000
                
                print(f"Response Status Code: {r.status_code}")
                print(f"Latency: {duration:.2f}ms")
                print("Response JSON:")
                print(json.dumps(r.json(), indent=2))
            finally:
                for f in opened_files:
                    f.close()
                    
        elif args[0] == "--verify":
            if len(args[1:]) != 2:
                print("\033[91mError: Usage is: python test_api.py --verify <current.jpg> '<embedding-json-string>'\033[0m")
                sys.exit(1)
            path = args[1]
            embedding_str = args[2]
            
            if not os.path.exists(path):
                print(f"\033[91mError: File not found: {path}\033[0m")
                sys.exit(1)
                
            try:
                # Check if embedding string is parseable
                json.loads(embedding_str)
            except Exception:
                print("\033[91mError: Embedding string is not valid JSON array.\033[0m")
                sys.exit(1)
                
            with open(path, 'rb') as f:
                files = {
                    'photo': (os.path.basename(path), f, 'image/jpeg')
                }
                data = {
                    'embedding': embedding_str
                }
                
                print("Sending verification request...")
                start_t = time.time()
                r = requests.post(f"{BASE_URL}/verify-face", headers=headers, files=files, data=data)
                duration = (time.time() - start_t) * 1000
                
                print(f"Response Status Code: {r.status_code}")
                print(f"Latency: {duration:.2f}ms")
                print("Response JSON:")
                print(json.dumps(r.json(), indent=2))

if __name__ == "__main__":
    main()
