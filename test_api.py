import requests
import json
from pathlib import Path

def test_image_classification(image_path, server_url="http://localhost:5000"):
    """
    Test the image classification API.
    
    Args:
        image_path: Path to the image file to classify
        server_url: URL of the Flask server
    """
    
    # Check if image file exists
    if not Path(image_path).exists():
        print(f"Error: Image file '{image_path}' not found.")
        return
    
    try:
        # Health check first
        print("Checking server health...")
        health_response = requests.get(f"{server_url}/health", timeout=10)
        
        if health_response.status_code == 200:
            health_data = health_response.json()
            print(f"Server Status: {health_data['status']}")
            print(f"Model Loaded: {health_data['model_loaded']}")
            
            if not health_data['model_loaded']:
                print("Model is not loaded. Cannot proceed with classification.")
                return
        else:
            print(f"Health check failed: {health_response.status_code}")
            return
        
        # Classify image
        print(f"\nClassifying image: {image_path}")
        
        with open(image_path, 'rb') as image_file:
            files = {'image': image_file}
            response = requests.post(f"{server_url}/classify", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("\n" + "="*50)
            print("CLASSIFICATION RESULTS")
            print("="*50)
            print(f"Status: {result['status']}")
            print(f"Classification: {result['classification'].upper()}")
            print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
            print("\nDetailed Probabilities:")
            print(f"  Normal: {result['details']['normal_probability']:.4f} ({result['details']['normal_probability']*100:.2f}%)")
            print(f"  Intermediate: {result['details']['intermediate_probability']:.4f} ({result['details']['intermediate_probability']*100:.2f}%)")
            print(f"  Severe: {result['details']['severe_probability']:.4f} ({result['details']['severe_probability']*100:.2f}%)")
            print("="*50)
        else:
            print(f"Classification failed: {response.status_code}")
            try:
                error_data = response.json()
                print(f"Error: {error_data.get('error', 'Unknown error')}")
            except:
                print(f"Response: {response.text}")
                
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the server. Make sure the Flask server is running.")
    except requests.exceptions.Timeout:
        print("Error: Request timed out. The server might be busy processing.")
    except Exception as e:
        print(f"Error: {str(e)}")

def test_with_curl_example():
    """Print curl command examples for testing the API."""
    print("\n" + "="*60)
    print("CURL COMMAND EXAMPLES")
    print("="*60)
    print("1. Health check:")
    print("   curl -X GET http://localhost:5000/health")
    print("\n2. Classify image:")
    print("   curl -X POST -F \"image=@your_image.jpg\" http://localhost:5000/classify")
    print("\n3. Example with response formatting:")
    print("   curl -X POST -F \"image=@your_image.jpg\" http://localhost:5000/classify | python -m json.tool")
    print("="*60)

if __name__ == "__main__":
    import sys
    
    # Print usage information
    print("Image Classification API Test Script")
    print("="*40)
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        test_image_classification(image_path)
    else:
        print("Usage: python test_api.py <path_to_image>")
        print("Example: python test_api.py sample_image.jpg")
        
    test_with_curl_example()
