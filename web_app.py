"""
MRI to CT Translation - Web Interface
Flask web application for the SCMIA model demo.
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
import json

# Add Models to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Models.pix2pix as Model

app = Flask(__name__)

# Global model variable
model = None
device = None

def init_model():
    """Initialize the model."""
    global model, device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Model.Pix2Pix(in_channels=1, out_channels=1, device=device, save_after=5)
    model.generator.eval()
    return device

def generate_synthetic_mri(size=256, seed=None):
    """Generate a synthetic MRI-like image."""
    if seed is not None:
        np.random.seed(seed)
    
    mri = np.random.rand(size, size).astype(np.float32) * 0.3
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    structure = np.exp(-(x**2 + y**2) / 0.5) * 0.4
    organ1 = np.exp(-((x-0.3)**2 + (y-0.2)**2) / 0.1) * 0.3
    organ2 = np.exp(-((x+0.2)**2 + (y-0.1)**2) / 0.15) * 0.25
    
    mri = mri + structure + organ1 + organ2
    mri = np.clip(mri, 0, 1)
    return mri

def generate_synthetic_ct(mri, size=256):
    """Generate a synthetic CT-like image from MRI structure."""
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    ct = mri * 0.8
    bone_mask = (np.abs(x) < 0.15) & (np.abs(y) < 0.15)
    ct[bone_mask] += 0.5
    spine = np.exp(-(x**2) / 0.02) * 0.4
    ct = ct + spine
    ct = np.clip(ct, 0, 1)
    return ct

def create_comparison_image(mri, ct_true, ct_pred):
    """Create a side-by-side comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    if isinstance(mri, torch.Tensor):
        mri = mri.detach().cpu().numpy()
    if isinstance(ct_true, torch.Tensor):
        ct_true = ct_true.detach().cpu().numpy()
    if isinstance(ct_pred, torch.Tensor):
        ct_pred = ct_pred.detach().cpu().numpy()
    
    if len(mri.shape) == 4:
        mri = mri[0, 0]
        ct_true = ct_true[0, 0]
        ct_pred = ct_pred[0, 0]
    elif len(mri.shape) == 3:
        mri = mri[0]
        ct_true = ct_true[0]
        ct_pred = ct_pred[0]
    
    axes[0].imshow(mri, cmap='gray')
    axes[0].set_title('Input MRI', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(ct_true, cmap='gray')
    axes[1].set_title('Target CT', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(ct_pred, cmap='gray')
    axes[2].set_title('Predicted CT', fontsize=12, fontweight='bold', color='#1f77b4')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    return img_base64

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SCMIA - MRI to CT Translation</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
        }
        header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        .card {
            background: white;
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 20px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        }
        .controls {
            display: flex;
            gap: 15px;
            align-items: center;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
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
        select, input[type="number"] {
            padding: 10px 15px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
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
        .metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }
        .metric-card h3 {
            font-size: 0.9rem;
            opacity: 0.9;
            margin-bottom: 8px;
        }
        .metric-card .value {
            font-size: 1.8rem;
            font-weight: bold;
        }
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .info-card {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 12px;
            border-left: 4px solid #667eea;
        }
        .info-card h4 {
            color: #667eea;
            margin-bottom: 10px;
        }
        .info-card ul {
            list-style: none;
            padding-left: 0;
        }
        .info-card li {
            padding: 5px 0;
            color: #555;
        }
        .info-card li:before {
            content: "✓ ";
            color: #667eea;
            font-weight: bold;
        }
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        .loading.active {
            display: block;
        }
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .status {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .status.ready {
            background: #d4edda;
            color: #155724;
        }
        footer {
            text-align: center;
            color: white;
            opacity: 0.8;
            margin-top: 30px;
            font-size: 0.9rem;
        }
        footer a {
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏥 SCMIA</h1>
            <p>Medical Image Translation: MRI to CT using Conditional GAN</p>
        </header>

        <div class="card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
                <h2>🔄 Image Translation Demo</h2>
                <span class="status ready">✅ Model Ready on {{ device }}</span>
            </div>

            <div class="controls">
                <button class="btn" onclick="generateImage()" id="genBtn">
                    🎲 Generate New Sample
                </button>
                <label>
                    Size:
                    <select id="size">
                        <option value="128">128×128</option>
                        <option value="256" selected>256×256</option>
                    </select>
                </label>
                <label>
                    Seed:
                    <input type="number" id="seed" value="42" min="0" max="1000">
                </label>
            </div>

            <div class="loading" id="loading">
                <div class="spinner"></div>
                <p>Generating synthetic medical images...</p>
            </div>

            <div class="image-container" id="result">
                <p style="color: #999;">Click "Generate New Sample" to start</p>
            </div>

            <div class="metrics" id="metrics" style="display: none;">
                <div class="metric-card">
                    <h3>L1 Loss (MAE)</h3>
                    <div class="value" id="l1loss">-</div>
                </div>
                <div class="metric-card">
                    <h3>MSE Loss</h3>
                    <div class="value" id="mseloss">-</div>
                </div>
            </div>
        </div>

        <div class="card">
            <h2>🏗️ Model Architecture</h2>
            <div class="info-grid">
                <div class="info-card">
                    <h4>Generator (U-Net)</h4>
                    <ul>
                        <li>Encoder-decoder structure</li>
                        <li>Skip connections</li>
                        <li>4 downsampling blocks</li>
                        <li>4 upsampling blocks</li>
                        <li>Outputs synthetic CT</li>
                    </ul>
                </div>
                <div class="info-card">
                    <h4>Discriminator (PatchGAN)</h4>
                    <ul>
                        <li>70×70 patch classifier</li>
                        <li>Convolutional layers</li>
                        <li>Strided convolutions</li>
                        <li>Per-patch real/fake</li>
                    </ul>
                </div>
                <div class="info-card">
                    <h4>Loss Functions</h4>
                    <ul>
                        <li>Adversarial loss (BCE)</li>
                        <li>L1 reconstruction loss</li>
                        <li>Weighted combination</li>
                        <li>λ = 100 for L1</li>
                    </ul>
                </div>
            </div>
        </div>

        <footer>
            <p>Made with ❤️ for medical imaging research | 
            <a href="https://github.com/Sudhanshu1304/SCMIA">GitHub</a></p>
        </footer>
    </div>

    <script>
        async function generateImage() {
            const btn = document.getElementById('genBtn');
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            const metrics = document.getElementById('metrics');
            const size = document.getElementById('size').value;
            const seed = document.getElementById('seed').value;

            btn.disabled = true;
            loading.classList.add('active');
            result.innerHTML = '';
            metrics.style.display = 'none';

            try {
                const response = await fetch(`/generate?size=${size}&seed=${seed}`);
                const data = await response.json();

                if (data.success) {
                    result.innerHTML = `<img src="data:image/png;base64,${data.image}" alt="MRI to CT Translation">`;
                    document.getElementById('l1loss').textContent = data.l1_loss.toFixed(4);
                    document.getElementById('mseloss').textContent = data.mse_loss.toFixed(4);
                    metrics.style.display = 'grid';
                } else {
                    result.innerHTML = `<p style="color: red;">Error: ${data.error}</p>`;
                }
            } catch (error) {
                result.innerHTML = `<p style="color: red;">Error: ${error.message}</p>`;
            }

            loading.classList.remove('active');
            btn.disabled = false;
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, device=device.upper())

@app.route('/generate')
def generate():
    try:
        size = int(request.args.get('size', 256))
        seed = int(request.args.get('seed', 42))
        
        # Generate synthetic MRI
        mri_np = generate_synthetic_mri(size=size, seed=seed)
        ct_true_np = generate_synthetic_ct(mri_np, size=size)
        
        # Convert to tensors
        mri_tensor = torch.from_numpy(mri_np).float().unsqueeze(0).unsqueeze(0).to(device)
        ct_true_tensor = torch.from_numpy(ct_true_np).float().unsqueeze(0).unsqueeze(0).to(device)
        
        # Model inference
        with torch.no_grad():
            ct_pred_tensor = model.generator(mri_tensor)
        
        # Calculate metrics
        l1_loss = nn.L1Loss()(ct_pred_tensor, ct_true_tensor).item()
        mse_loss = nn.MSELoss()(ct_pred_tensor, ct_true_tensor).item()
        
        # Create comparison image
        img_base64 = create_comparison_image(mri_tensor, ct_true_tensor, ct_pred_tensor)
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'l1_loss': l1_loss,
            'mse_loss': mse_loss
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    print("Initializing SCMIA model...")
    init_model()
    print(f"Model loaded on {device}")
    print("Starting web server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
