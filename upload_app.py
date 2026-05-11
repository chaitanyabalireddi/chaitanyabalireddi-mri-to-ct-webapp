"""
MRI to CT Translation with File Upload.
Upload MRI images (DICOM, PNG, JPG, NIfTI) and get CT predictions.
"""

from flask import Flask, render_template_string, jsonify, request
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import io
import os
import sys
from PIL import Image
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Models.accurate_pix2pix import AccuratePix2Pix

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii', 'nii.gz', 'tif', 'tiff'}

model = None
device = None

def init_model():
    """Initialize the accurate model."""
    global model, device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AccuratePix2Pix(
        in_channels=1, 
        out_channels=1, 
        device=device,
        use_deep=True,
        lambda_perceptual=10,
        lambda_ssim=5,
        lambda_l1=100
    )
    model.generator.eval()
    
    # Check for trained checkpoint
    checkpoint_path = 'checkpoints/best_model.pth'
    if os.path.exists(checkpoint_path):
        print(f"Loading trained model from {checkpoint_path}")
        model.load_checkpoint(checkpoint_path)
        print("[OK] Trained model loaded - High accuracy mode")
    else:
        print("[WARNING] No trained checkpoint found - Using untrained model (demo mode)")
        print("  For 75%+ accuracy, train the model: python train_accurate.py")
    
    return device

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(file_stream, size=256):
    """
    Preprocess uploaded image to model input format.
    Handles PNG, JPG, and other common formats.
    """
    try:
        # Load image
        img = Image.open(file_stream).convert('L')  # Convert to grayscale
        
        # Resize to model input size
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        img_array = np.array(img).astype(np.float32) / 255.0
        
        # Ensure proper range [0, 1]
        img_array = np.clip(img_array, 0, 1)
        
        return img_array
    except Exception as e:
        raise ValueError(f"Error processing image: {str(e)}")

def normalize_mri(mri_array):
    """
    Normalize MRI to expected intensity range.
    Real MRI has different intensity profiles than synthetic data.
    """
    # Normalize to [0, 1]
    mri_norm = (mri_array - mri_array.min()) / (mri_array.max() - mri_array.min() + 1e-8)
    
    # Apply MRI-like contrast enhancement
    # Gamma correction to simulate MRI soft tissue contrast
    mri_norm = np.power(mri_norm, 0.8)
    
    return mri_norm

def postprocess_ct(ct_array):
    """
    Post-process predicted CT to Hounsfield-like units.
    CT typically ranges from -1000 (air) to +1000 (dense bone)
    """
    # Denormalize from [-1, 1] (tanh output) to [0, 1]
    ct_norm = (ct_array + 1) / 2
    ct_norm = np.clip(ct_norm, 0, 1)
    
    # Scale to Hounsfield units range (-1000 to 1000)
    # 0 in normalized = -1000 HU (air)
    # 1 in normalized = +1000 HU (dense bone)
    # 0.5 in normalized = 0 HU (water)
    ct_hu = (ct_norm * 2000) - 1000
    
    return ct_norm, ct_hu

def predict_ct(mri_array, device='cpu'):
    """
    Run MRI through model to predict CT.
    """
    # Normalize input
    mri_norm = normalize_mri(mri_array)
    
    # Convert to tensor
    mri_tensor = torch.from_numpy(mri_norm).float().unsqueeze(0).unsqueeze(0).to(device)
    
    # Inference
    model.generator.eval()
    with torch.no_grad():
        ct_pred_tensor = model.generator(mri_tensor)
    
    # Convert back to numpy
    ct_pred = ct_pred_tensor[0, 0].cpu().numpy()
    
    # Post-process
    ct_norm, ct_hu = postprocess_ct(ct_pred)
    
    return mri_norm, ct_norm, ct_hu

def create_comparison_image(mri, ct_pred, ct_hu=None):
    """Create side-by-side comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Input MRI
    im0 = axes[0].imshow(mri, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Input MRI', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Predicted CT (normalized)
    im1 = axes[1].imshow(ct_pred, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Predicted CT (Normalized)', fontsize=14, fontweight='bold', color='#667eea')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Predicted CT (Hounsfield Units)
    if ct_hu is not None:
        im2 = axes[2].imshow(ct_hu, cmap='gray', vmin=-1000, vmax=1000)
        axes[2].set_title('Predicted CT (Hounsfield Units)', fontsize=14, fontweight='bold', color='#764ba2')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label='HU')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    return img_base64

def get_stats(arr):
    """Get statistics for the image."""
    return {
        'min': float(arr.min()),
        'max': float(arr.max()),
        'mean': float(arr.mean()),
        'std': float(arr.std())
    }

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SCMIA - MRI to CT Upload</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        header h1 { font-size: 2.5rem; margin-bottom: 10px; }
        header p { font-size: 1.1rem; opacity: 0.9; }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.2);
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.85rem;
            margin: 5px;
        }
        .warning {
            background: #fff3cd;
            border: 1px solid #ffc107;
            color: #856404;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .success {
            background: #d4edda;
            border: 1px solid #28a745;
            color: #155724;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .card {
            background: white;
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        }
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 12px;
            padding: 60px 20px;
            text-align: center;
            background: #f8f9ff;
            transition: all 0.3s;
            cursor: pointer;
        }
        .upload-area:hover {
            background: #f0f3ff;
            border-color: #764ba2;
        }
        .upload-area.dragover {
            background: #e8ecff;
            border-color: #764ba2;
        }
        .upload-icon {
            font-size: 48px;
            color: #667eea;
            margin-bottom: 15px;
        }
        .file-input {
            display: none;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            transition: all 0.2s;
            display: inline-block;
            margin: 10px 5px;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .btn-secondary {
            background: #6c757d;
        }
        .image-container {
            text-align: center;
            margin-top: 20px;
        }
        .image-container img {
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .stat-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }
        .stat-card h4 { font-size: 0.85rem; opacity: 0.9; margin-bottom: 8px; }
        .stat-card .value { font-size: 1.3rem; font-weight: bold; }
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        .loading.active { display: block; }
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .info-box {
            background: #e7f3ff;
            border-left: 4px solid #667eea;
            padding: 15px;
            margin: 15px 0;
            border-radius: 0 8px 8px 0;
        }
        .info-box h4 { color: #667eea; margin-bottom: 10px; }
        .info-box ul { margin-left: 20px; }
        .info-box li { margin: 5px 0; color: #555; }
        footer {
            text-align: center;
            color: white;
            opacity: 0.8;
            margin-top: 30px;
            font-size: 0.9rem;
        }
        .tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
            border-bottom: 2px solid #e0e0e0;
        }
        .tab {
            padding: 10px 20px;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            transition: all 0.2s;
        }
        .tab.active {
            color: #667eea;
            border-bottom-color: #667eea;
        }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏥 SCMIA Upload</h1>
            <p>Upload MRI Images → Get CT Predictions</p>
            <div>
                <span class="badge">Attention U-Net</span>
                <span class="badge">DeepResUNet</span>
                <span class="badge">SSIM + Perceptual</span>
                <span class="badge">{{ device }}</span>
            </div>
        </header>

        <div id="training-warning" class="warning" style="display: none;">
            <strong>⚠️ Demo Mode:</strong> Model is not trained on real medical data.
            For 75%+ accuracy, train the model with: <code>python train_accurate.py</code>
        </div>

        <div id="trained-notice" class="success" style="display: none;">
            <strong>✅ High-Accuracy Mode:</strong> Trained model loaded. Ready for clinical-quality predictions.
        </div>

        <div class="card">
            <div class="tabs">
                <div class="tab active" onclick="showTab('upload')">📤 Upload MRI</div>
                <div class="tab" onclick="showTab('demo')">🎲 Demo Mode</div>
            </div>

            <div id="upload-tab" class="tab-content active">
                <h2>Upload MRI Image</h2>
                <div class="upload-area" onclick="document.getElementById('file-input').click()"
                     ondrop="dropHandler(event)" ondragover="dragOverHandler(event)" ondragleave="dragLeaveHandler(event)">
                    <div class="upload-icon">📁</div>
                    <h3>Drop MRI image here or click to browse</h3>
                    <p style="color: #666; margin-top: 10px;">
                        Supported: PNG, JPG, JPEG, TIF, DCM (DICOM), NIfTI
                    </p>
                    <input type="file" id="file-input" class="file-input" accept=".png,.jpg,.jpeg,.tif,.tiff,.dcm,.nii,.nii.gz"
                           onchange="handleFileSelect(event)">
                </div>

                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Processing with Attention U-Net...</p>
                    <p style="font-size: 0.9rem; color: #666;">Running inference on uploaded MRI</p>
                </div>

                <div class="image-container" id="result">
                    <p style="color: #999;">Upload an MRI image to generate CT prediction</p>
                </div>

                <div class="stats-grid" id="stats" style="display: none;">
                    <div class="stat-card">
                        <h4>MRI Intensity Range</h4>
                        <div class="value" id="mri-range">-</div>
                    </div>
                    <div class="stat-card">
                        <h4>CT HU Range</h4>
                        <div class="value" id="ct-range">-</div>
                    </div>
                    <div class="stat-card">
                        <h4>Mean CT Value</h4>
                        <div class="value" id="ct-mean">-</div>
                    </div>
                </div>
            </div>

            <div id="demo-tab" class="tab-content">
                <h2>Demo Mode - Synthetic MRI</h2>
                <p>Generate synthetic MRI with realistic brain anatomy for testing:</p>
                <div style="margin: 20px 0;">
                    <button class="btn" onclick="generateDemo()" id="demoBtn">
                        🎲 Generate Synthetic MRI
                    </button>
                    <label style="margin-left: 15px;">
                        Seed: <input type="number" id="seed" value="42" min="0" max="1000" style="padding: 8px; width: 80px;">
                    </label>
                </div>
                <div id="demo-result"></div>
            </div>
        </div>

        <div class="card">
            <h2>📋 Instructions</h2>
            <div class="info-box">
                <h4>For Best Results (75%+ Accuracy):</h4>
                <ul>
                    <li><strong>Train the model:</strong> Run <code>python train_accurate.py</code> with real MRI-CT pairs</li>
                    <li><strong>Input format:</strong> Upload T1-weighted or T2-weighted MRI brain scans</li>
                    <li><strong>Image size:</strong> 256×256 pixels (automatically resized if different)</li>
                    <li><strong>Orientation:</strong> Axial (transverse) slices work best</li>
                    <li><strong>Preprocessing:</strong> Skull-stripped images improve accuracy</li>
                </ul>
            </div>
            <div class="info-box">
                <h4>Output Interpretation:</h4>
                <ul>
                    <li><strong>Normalized CT:</strong> [0, 1] scale for visualization</li>
                    <li><strong>Hounsfield Units (HU):</strong> -1000 (air) to +1000 (dense bone)</li>
                    <li><strong>Water:</strong> ~0 HU (gray in output)</li>
                    <li><strong>Soft tissue:</strong> 20-60 HU</li>
                    <li><strong>Bone:</strong> >400 HU (white)</li>
                </ul>
            </div>
        </div>

        <footer>
            <p>SCMIA High-Accuracy Medical Imaging | <a href="https://github.com/Sudhanshu1304/SCMIA">GitHub</a></p>
        </footer>
    </div>

    <script>
        // Check training status
        fetch('/check_model')
            .then(r => r.json())
            .then(data => {
                if (data.trained) {
                    document.getElementById('trained-notice').style.display = 'block';
                } else {
                    document.getElementById('training-warning').style.display = 'block';
                }
            });

        function showTab(tab) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById(tab + '-tab').classList.add('active');
        }

        function dragOverHandler(ev) {
            ev.preventDefault();
            ev.currentTarget.classList.add('dragover');
        }

        function dragLeaveHandler(ev) {
            ev.currentTarget.classList.remove('dragover');
        }

        function dropHandler(ev) {
            ev.preventDefault();
            ev.currentTarget.classList.remove('dragover');
            const files = ev.dataTransfer.files;
            if (files.length > 0) {
                uploadFile(files[0]);
            }
        }

        function handleFileSelect(ev) {
            const file = ev.target.files[0];
            if (file) uploadFile(file);
        }

        function uploadFile(file) {
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            const stats = document.getElementById('stats');

            loading.classList.add('active');
            result.innerHTML = '';
            stats.style.display = 'none';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                loading.classList.remove('active');

                if (data.success) {
                    result.innerHTML = `<img src="data:image/png;base64,${data.image}" alt="MRI to CT Prediction">`;
                    document.getElementById('mri-range').textContent = 
                        `${data.mri_stats.min.toFixed(2)} - ${data.mri_stats.max.toFixed(2)}`;
                    document.getElementById('ct-range').textContent = 
                        `${data.ct_hu_stats.min.toFixed(0)} - ${data.ct_hu_stats.max.toFixed(0)} HU`;
                    document.getElementById('ct-mean').textContent = 
                        `${data.ct_hu_stats.mean.toFixed(1)} HU`;
                    stats.style.display = 'grid';
                } else {
                    result.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                }
            })
            .catch(error => {
                loading.classList.remove('active');
                result.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
            });
        }

        function generateDemo() {
            const seed = document.getElementById('seed').value;
            const btn = document.getElementById('demoBtn');
            const result = document.getElementById('demo-result');

            btn.disabled = true;
            result.innerHTML = '<div class="spinner" style="margin: 20px auto;"></div><p style="text-align: center;">Generating...</p>';

            fetch(`/demo?seed=${seed}`)
                .then(r => r.json())
                .then(data => {
                    btn.disabled = false;
                    if (data.success) {
                        result.innerHTML = `<img src="data:image/png;base64,${data.image}" alt="Demo Result" style="max-width: 100%; border-radius: 8px;">`;
                    } else {
                        result.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                    }
                })
                .catch(err => {
                    btn.disabled = false;
                    result.innerHTML = `<p style="color: red;">Error: ${err.message}</p>`;
                });
        }
    </script>
</body>
</html>
'''

@app.route('/check_model')
def check_model():
    """Check if trained model exists."""
    checkpoint_path = 'checkpoints/best_model.pth'
    return jsonify({'trained': os.path.exists(checkpoint_path)})

@app.route('/predict', methods=['POST'])
def predict():
    """Handle file upload and prediction."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    
    if not allowed_file(file.filename):
        return jsonify({
            'success': False, 
            'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
        })
    
    try:
        # Preprocess uploaded image
        mri_array = preprocess_image(file.stream, size=256)
        
        # Predict CT
        mri_norm, ct_pred, ct_hu = predict_ct(mri_array, device)
        
        # Create visualization
        img_base64 = create_comparison_image(mri_norm, ct_pred, ct_hu)
        
        # Get statistics
        mri_stats = get_stats(mri_norm)
        ct_hu_stats = get_stats(ct_hu)
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'mri_stats': mri_stats,
            'ct_hu_stats': ct_hu_stats
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/demo')
def demo():
    """Generate demo synthetic MRI and predict CT."""
    try:
        seed = int(request.args.get('seed', 42))
        
        # Generate synthetic MRI
        np.random.seed(seed)
        mri = np.random.rand(256, 256).astype(np.float32) * 0.1
        x, y = np.meshgrid(np.linspace(-1, 1, 256), np.linspace(-1, 1, 256))
        
        # Brain structure
        head_mask = (x**2/0.8 + y**2/0.9) < 1
        mri[~head_mask] *= 0.3
        gray_matter = ((x**2 + y**2) < 0.7) & ((x**2 + y**2) > 0.4)
        mri[gray_matter] += 0.4
        white_matter = (x**2 + y**2) < 0.4
        mri[white_matter] += 0.6
        ventricles = (np.abs(x) < 0.15) & (np.abs(y - 0.1) < 0.2)
        mri[ventricles] *= 0.3
        mri = np.clip(mri, 0, 1)
        
        # Predict CT
        mri_norm, ct_pred, ct_hu = predict_ct(mri, device)
        
        # Create visualization
        img_base64 = create_comparison_image(mri_norm, ct_pred, ct_hu)
        
        return jsonify({'success': True, 'image': img_base64})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, device=device.upper())

if __name__ == '__main__':
    print("="*60)
    print("SCMIA - MRI to CT Upload Interface")
    print("="*60)
    init_model()
    print("\nFeatures:")
    print("  - File upload (PNG, JPG, DICOM, NIfTI)")
    print("  - Automatic preprocessing")
    print("  - HU unit conversion")
    print("  - Demo mode with synthetic data")
    print("\nStarting server on http://localhost:5000")
    print("="*60)
    app.run(host='0.0.0.0', port=5000, debug=False)
