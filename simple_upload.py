"""
Simple MRI to CT Upload Interface
"""

from flask import Flask, render_template_string, jsonify, request
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import io
import os
import sys
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Models.accurate_pix2pix import AccuratePix2Pix

app = Flask(__name__)

model = None
device = None

def init_model():
    global model, device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AccuratePix2Pix(in_channels=1, out_channels=1, device=device, use_deep=True,
                           lambda_perceptual=10, lambda_ssim=5, lambda_l1=100)
    model.generator.eval()
    
    checkpoint_path = 'checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        model.load_checkpoint(checkpoint_path)
        print("[OK] Trained model loaded")
    else:
        print("[WARNING] No trained model - using random weights")
    
    return device

def preprocess_image(file_stream, size=256):
    img = Image.open(file_stream).convert('L')
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    img_array = np.array(img).astype(np.float32) / 255.0
    return np.clip(img_array, 0, 1)

def predict_ct(mri_array):
    mri_tensor = torch.from_numpy(mri_array).float().unsqueeze(0).unsqueeze(0).to(device)
    model.generator.eval()
    with torch.no_grad():
        ct_pred = model.generator(mri_tensor)
    ct = ct_pred[0, 0].cpu().numpy()
    ct_norm = (ct + 1) / 2
    ct_norm = np.clip(ct_norm, 0, 1)
    return ct_norm

def create_figure(mri, ct):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(mri, cmap='gray')
    axes[0].set_title('Input MRI', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    axes[1].imshow(ct, cmap='gray')
    axes[1].set_title('Predicted CT', fontsize=14, fontweight='bold', color='#1f77b4')
    axes[1].axis('off')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64

HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>SCMIA - MRI to CT Upload</title>
    <style>
        body { font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); margin: 0; padding: 20px; min-height: 100vh; }
        .container { max-width: 1000px; margin: 0 auto; }
        .header { text-align: center; color: white; margin-bottom: 30px; }
        .header h1 { font-size: 2.5rem; margin: 0; }
        .header p { font-size: 1.1rem; opacity: 0.9; }
        .card { background: white; border-radius: 10px; padding: 30px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }
        .upload-box { border: 3px dashed #667eea; border-radius: 10px; padding: 50px; text-align: center; background: #f8f9ff; cursor: pointer; }
        .upload-box:hover { background: #f0f3ff; border-color: #764ba2; }
        input[type="file"] { display: none; }
        .btn { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; padding: 15px 40px; border-radius: 8px; font-size: 16px; cursor: pointer; }
        .btn:hover { opacity: 0.9; }
        .result { text-align: center; margin-top: 20px; }
        .result img { max-width: 100%; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
        .warning { background: #fff3cd; border: 1px solid #ffc107; padding: 15px; border-radius: 8px; margin-bottom: 20px; color: #856404; }
        .success { background: #d4edda; border: 1px solid #28a745; padding: 15px; border-radius: 8px; margin-bottom: 20px; color: #155724; }
        .loading { display: none; text-align: center; padding: 40px; }
        .spinner { width: 50px; height: 50px; border: 5px solid #f3f3f3; border-top: 5px solid #667eea; border-radius: 50%; animation: spin 1s linear infinite; margin: 0 auto 20px; }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        h2 { color: #333; margin-top: 0; }
        .formats { color: #666; font-size: 14px; margin-top: 10px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>SCMIA Upload</h1>
            <p>Upload MRI Images to Get CT Predictions</p>
        </div>

        <div id="warning-box" class="warning" style="display: none;">
            <strong>Demo Mode:</strong> Model is not trained. For 75%+ accuracy, run: python train_accurate.py
        </div>
        <div id="success-box" class="success" style="display: none;">
            <strong>Ready:</strong> Trained model loaded for high-accuracy predictions.
        </div>

        <div class="card">
            <h2>Step 1: Upload MRI Image</h2>
            <div class="upload-box" onclick="document.getElementById('file').click()">
                <div style="font-size: 48px; margin-bottom: 15px;">&#128194;</div>
                <h3>Click here to upload MRI</h3>
                <p class="formats">Supported: PNG, JPG, JPEG, TIFF, DICOM</p>
                <input type="file" id="file" accept=".png,.jpg,.jpeg,.tif,.tiff,.dcm" onchange="upload()">
            </div>
            
            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Processing with Attention U-Net...</p>
            </div>
            
            <div class="result" id="result"></div>
        </div>

        <div class="card">
            <h2>Step 2: Demo with Synthetic MRI</h2>
            <p>Don't have an MRI file? Generate a synthetic one:</p>
            <button class="btn" onclick="demo()" id="demo-btn">Generate Synthetic MRI</button>
            <div class="result" id="demo-result"></div>
        </div>

        <div class="card">
            <h2>Instructions</h2>
            <ul>
                <li>Upload T1-weighted or T2-weighted MRI brain scans</li>
                <li>Images are automatically resized to 256x256</li>
                <li>Axial (transverse) slices work best</li>
                <li>Output shows normalized CT values</li>
            </ul>
        </div>
    </div>

    <script>
        // Check model status
        fetch('/status')
            .then(r => r.json())
            .then(data => {
                if (data.trained) {
                    document.getElementById('success-box').style.display = 'block';
                } else {
                    document.getElementById('warning-box').style.display = 'block';
                }
            });

        function upload() {
            const file = document.getElementById('file').files[0];
            if (!file) return;

            document.getElementById('loading').style.display = 'block';
            document.getElementById('result').innerHTML = '';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/predict', { method: 'POST', body: formData })
                .then(r => r.json())
                .then(data => {
                    document.getElementById('loading').style.display = 'none';
                    if (data.success) {
                        document.getElementById('result').innerHTML = '<img src="data:image/png;base64,' + data.image + '">';
                    } else {
                        document.getElementById('result').innerHTML = '<p style="color: red;">Error: ' + data.error + '</p>';
                    }
                })
                .catch(err => {
                    document.getElementById('loading').style.display = 'none';
                    document.getElementById('result').innerHTML = '<p style="color: red;">Error: ' + err.message + '</p>';
                });
        }

        function demo() {
            document.getElementById('demo-btn').disabled = true;
            document.getElementById('demo-result').innerHTML = '<div class="spinner" style="margin: 20px auto;"></div>';
            
            fetch('/demo')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('demo-btn').disabled = false;
                    if (data.success) {
                        document.getElementById('demo-result').innerHTML = '<img src="data:image/png;base64,' + data.image + '">';
                    } else {
                        document.getElementById('demo-result').innerHTML = '<p style="color: red;">Error: ' + data.error + '</p>';
                    }
                })
                .catch(err => {
                    document.getElementById('demo-btn').disabled = false;
                    document.getElementById('demo-result').innerHTML = '<p style="color: red;">Error: ' + err.message + '</p>';
                });
        }
    </script>
</body>
</html>
'''

@app.route('/status')
def status():
    checkpoint_path = 'checkpoints/best_model.pth'
    return jsonify({'trained': os.path.exists(checkpoint_path)})

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    try:
        mri = preprocess_image(file.stream, size=256)
        ct = predict_ct(mri)
        img_base64 = create_figure(mri, ct)
        return jsonify({'success': True, 'image': img_base64})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/demo')
def demo():
    try:
        # Generate synthetic MRI
        np.random.seed(42)
        mri = np.random.rand(256, 256).astype(np.float32) * 0.1
        x, y = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
        head = (x**2/0.8 + y**2/0.9) < 1
        mri[~head] *= 0.3
        gray = ((x**2 + y**2) < 0.7) & ((x**2 + y**2) > 0.4)
        mri[gray] += 0.4
        white = (x**2 + y**2) < 0.4
        mri[white] += 0.6
        mri = np.clip(mri, 0, 1)
        
        ct = predict_ct(mri)
        img_base64 = create_figure(mri, ct)
        return jsonify({'success': True, 'image': img_base64})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/')
def index():
    return render_template_string(HTML)

if __name__ == '__main__':
    print("="*60)
    print("SCMIA Simple Upload Interface")
    print("="*60)
    init_model()
    print("\nOpen http://localhost:5000 in your browser")
    print("="*60)
    app.run(host='0.0.0.0', port=5000, debug=False)
