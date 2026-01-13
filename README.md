# Flask SigLIP Image Classification Server

A Flask-based REST API server that uses the SigLIP (Sigmoid Loss for Language Image Pre-training) model to classify images into three severity categories: "normal", "intermediate", and "severe".

## Features

- 🖼️ **Image Upload**: Supports multiple image formats (PNG, JPG, JPEG, GIF, BMP, TIFF)
- 🤖 **SigLIP Model**: Uses Google's SigLIP model for image-text matching
- 📊 **Classification**: Returns severity classification with confidence scores
- 🚀 **REST API**: Simple POST endpoint for image classification
- 🏥 **Health Check**: Endpoint to verify server and model status

## Installation

1. **Clone or download the project files**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create uploads directory** (will be created automatically):
   ```bash
   mkdir uploads
   ```

## Usage

### Starting the Server

```bash
python app.py
```

The server will start on `http://localhost:5000` and automatically download the SigLIP model on first run.

### API Endpoints

#### Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### Image Classification
```bash
POST /classify
```

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Image file with field name "image"

**Response:**
```json
{
  "status": "success",
  "classification": "normal",
  "confidence": 0.8543,
  "details": {
    "normal_probability": 0.8543,
    "intermediate_probability": 0.1231,
    "severe_probability": 0.0226
  }
}
```

### Testing the API

#### Using Python test script:
```bash
python test_api.py path/to/your/image.jpg
```

#### Using curl:
```bash
# Health check
curl -X GET http://localhost:5000/health

# Classify image
curl -X POST -F "image=@your_image.jpg" http://localhost:5000/classify
```

#### Using Python requests:
```python
import requests

# Health check
response = requests.get('http://localhost:5000/health')
print(response.json())

# Classify image
with open('your_image.jpg', 'rb') as f:
    files = {'image': f}
    response = requests.post('http://localhost:5000/classify', files=files)
    print(response.json())
```

## Classification Categories

The API classifies images into three categories:

- **normal**: Images showing normal/healthy conditions
- **intermediate**: Images showing moderate severity conditions  
- **severe**: Images showing high severity conditions

## File Size Limits

- Maximum file size: 16MB
- Supported formats: PNG, JPG, JPEG, GIF, BMP, TIFF

## Error Handling

The API provides detailed error messages for common issues:

- Missing image file
- Unsupported file format
- File too large
- Model loading errors
- Processing errors

## Model Information

This server uses Google's SigLIP model (`google/siglip-base-patch16-224`), which is designed for:
- Zero-shot image classification
- Image-text matching
- Multi-modal understanding

The model will be automatically downloaded from Hugging Face on first run (~1GB download).

## Requirements

- Python 3.8+
- Flask
- PyTorch
- Transformers
- Pillow (PIL)
- NumPy

## Development

### Project Structure
```
garudaa/
├── app.py              # Main Flask application
├── requirements.txt    # Python dependencies
├── test_api.py        # API testing script
├── README.md          # This file
└── uploads/           # Directory for temporary file uploads
```

### Adding Custom Classification Logic

To modify the classification categories or logic, edit the `classify_image_severity` function in `app.py`:

```python
# Define your custom labels
text_labels = [
    "your custom label 1",
    "your custom label 2", 
    "your custom label 3"
]
```

### Performance Considerations

- First request may be slow due to model initialization
- GPU acceleration available if CUDA is installed
- Consider using a production WSGI server (gunicorn, uwsgi) for deployment

## Troubleshooting

### Common Issues

1. **Model download fails**: Check internet connection and disk space
2. **Out of memory**: Reduce image size or use CPU instead of GPU
3. **Import errors**: Ensure all dependencies are installed with correct versions

### Logs

The server provides detailed console output for debugging:
- Model loading status
- Request processing information
- Error messages with stack traces
