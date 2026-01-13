from flask import Flask, request, jsonify
import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image
import io
import numpy as np
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Global variables for model and processor
processor = None
model = None

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_siglip_model():
    """Load the SigLIP model and processor."""
    global processor, model
    try:
        model_name = "google/siglip-base-patch16-224"
        processor = AutoProcessor.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()  # Set to evaluation mode
        print("SigLIP model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading SigLIP model: {str(e)}")
        return False

def classify_image_severity(image, text_labels):
    """
    Classify image severity using SigLIP model.
    
    Args:
        image: PIL Image object
        text_labels: List of text labels for classification
    
    Returns:
        Dictionary with classification results
    """
    try:
        # Process the image and text
        inputs = processor(text=text_labels, images=image, return_tensors="pt", padding=True)
        
        # Get model outputs
        with torch.no_grad():
            outputs = model(**inputs)
            
        # Calculate similarities between image and text
        logits_per_image = outputs.logits_per_image
        probs = torch.softmax(logits_per_image, dim=-1)
        
        # Get the most likely classification
        predicted_idx = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][predicted_idx].item()
        
        return {
            "predicted_index": predicted_idx,
            "confidence": float(confidence),
            "probabilities": probs[0].tolist()
        }
    except Exception as e:
        raise Exception(f"Error during image classification: {str(e)}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None and processor is not None
    })

@app.route('/classify', methods=['POST'])
def classify_image():
    """
    POST endpoint to classify image severity.
    Expects multipart/form-data with an image file.
    """
    try:
        # Check if model is loaded
        if model is None or processor is None:
            return jsonify({
                "error": "Model not loaded. Please check server logs."
            }), 500
        
        # Check if image file is present in request
        if 'image' not in request.files:
            return jsonify({
                "error": "No image file provided. Please upload an image using the 'image' field."
            }), 400
        
        file = request.files['image']
        
        # Check if file is selected
        if file.filename == '':
            return jsonify({
                "error": "No file selected."
            }), 400
        
        # Check if file type is allowed
        if not allowed_file(file.filename):
            return jsonify({
                "error": f"File type not allowed. Supported formats: {', '.join(ALLOWED_EXTENSIONS)}"
            }), 400
        
        # Read and process the image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # STAGE 1: Check if person has injuries
        stage1_labels = [
            "an image of a healthy person with no visible injuries",
            "an image of a person with visible injuries or wounds"
        ]
        
        stage1_result = classify_image_severity(image, stage1_labels)
        injury_prob = stage1_result["probabilities"][1]
        
        # If injury probability is low, classify as normal and stop
        if injury_prob < 0.55:
            return jsonify({
                "status": "success",
                "classification": "normal",
                "confidence": stage1_result["probabilities"][0],
                "details": {
                    "stage": 1,
                    "injury_probability": injury_prob,
                    "normal_probability": stage1_result["probabilities"][0],
                    "intermediate_probability": 0.0,
                    "severe_probability": 0.0
                }
            })
        
        # STAGE 2: Classify severity (only if injured)
        stage2_labels = [
            "an image of a person with moderate injuries",
            "an image of a person with severe injuries such as heavy bleeding"
        ]
        
        stage2_result = classify_image_severity(image, stage2_labels)
        severe_prob = stage2_result["probabilities"][1]
        moderate_prob = stage2_result["probabilities"][0]
        
        # Determine final classification based on severe probability threshold
        if severe_prob > 0.6:
            classification = "severe"
            confidence = severe_prob
        else:
            classification = "intermediate"
            confidence = moderate_prob
        
        return jsonify({
            "status": "success",
            "classification": classification,
            "confidence": confidence,
            "details": {
                "stage": 2,
                "injury_probability": injury_prob,
                "normal_probability": 0.0,
                "intermediate_probability": moderate_prob,
                "severe_probability": severe_prob
            }
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({
        "error": "File too large. Maximum size is 16MB."
    }), 413

if __name__ == '__main__':
    print("Starting Flask server...")
    print("Loading SigLIP model...")
    
    if load_siglip_model():
        print("Server starting on http://localhost:5000")
        print("Available endpoints:")
        print("  GET  /health - Health check")
        print("  POST /classify - Image classification")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Server not started.")
