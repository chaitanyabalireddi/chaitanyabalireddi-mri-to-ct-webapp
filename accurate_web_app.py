"""
High-Accuracy MRI to CT Web Interface.
Uses Attention U-Net with SSIM and Perceptual losses.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Models.accurate_pix2pix import AccuratePix2Pix

app = Flask(__name__)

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
    return device

def generate_realistic_mri(size=256, seed=None):
    """Generate realistic MRI with anatomical structures."""
    if seed is not None:
        np.random.seed(seed)
    
    mri = np.random.rand(size, size).astype(np.float32) * 0.1
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    
    # Head shape
    head_mask = (x**2/0.8 + y**2/0.9) < 1
    mri[~head_mask] *= 0.3
    
    # Gray matter
    gray_matter = ((x**2 + y**2) < 0.7) & ((x**2 + y**2) > 0.4)
    mri[gray_matter] += 0.4 + np.random.rand(gray_matter.sum()) * 0.2
    
    # White matter
    white_matter = (x**2 + y**2) < 0.4
    mri[white_matter] += 0.6 + np.random.rand(white_matter.sum()) * 0.2
    
    # Ventricles
    ventricles = (np.abs(x) < 0.15) & (np.abs(y - 0.1) < 0.2)
    mri[ventricles] *= 0.3
    
    # Texture
    mri += np.random.randn(size, size) * 0.05
    
    return np.clip(mri, 0, 1)

def generate_realistic_ct(mri, seed, size=256):
    """Generate realistic CT from MRI structure."""
    if seed is not None:
        np.random.seed(seed + 1000)
    
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size))
    
    ct = mri * 0.5
    
    # Bone (skull)
    skull = ((x**2/0.85 + y**2/0.95) < 1) & ((x**2/0.75 + y**2/0.85) > 1)
    ct[skull] += 0.8
    
    # Spine
    spine = (np.abs(x) < 0.05) & (y < 0.3)
    ct[spine] += 0.9
    
    # Ventricles (fluid - dark)
    ventricles = (np.abs(x) < 0.15) & (np.abs(y - 0.1) < 0.2)
    ct[ventricles] = 0.05
    
    # Soft tissue
    soft_tissue = (x**2 + y**2) < 0.75
    ct[soft_tissue] += 0.1
    
    ct += np.random.randn(size, size) * 0.02
    
    return np.clip(ct, 0, 1)

def create_comparison_image(mri, ct_true, ct_pred, metrics=None):
    """Create comparison figure with metrics."""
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
    
    pred_title = 'Predicted CT'
    if metrics:
        pred_title += f"\nL1: {metrics['l1']:.4f} | SSIM: {metrics['ssim']:.4f}"
    axes[2].imshow(ct_pred, cmap='gray')
    axes[2].set_title(pred_title, fontsize=12, fontweight='bold', color='#667eea')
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
    <title>SCMIA - High-Accuracy MRI to CT</title>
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
            transition: all 0.2s;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
        select, input[type="number"] {
            padding: 10px 15px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 14px;
        }
        .image-container { text-align: center; margin-top: 20px; }
        .image-container img {
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }
        .metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }
        .metric-card h3 { font-size: 0.85rem; opacity: 0.9; margin-bottom: 8px; }
        .metric-card .value { font-size: 1.5rem; font-weight: bold; }
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        .info-card {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 12px;
            border-left: 4px solid #667eea;
        }
        .info-card h4 { color: #667eea; margin-bottom: 10px; }
        .info-card ul { list-style: none; padding-left: 0; }
        .info-card li { padding: 5px 0; color: #555; font-size: 0.9rem; }
        .info-card li:before { content: "✓ "; color: #667eea; font-weight: bold; }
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
        .feature-box {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        .feature-box h4 { color: #764ba2; margin-bottom: 5px; }
        footer {
            text-align: center;
            color: white;
            opacity: 0.8;
            margin-top: 30px;
            font-size: 0.9rem;
        }
        footer a { color: white; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏥 SCMIA Pro</h1>
            <p>High-Accuracy Medical Image Translation: MRI to CT</p>
            <div>
                <span class="badge">Attention U-Net</span>
                <span class="badge">Multi-Scale Discriminator</span>
                <span class="badge">SSIM + Perceptual Loss</span>
                <span class="badge">{{ device }}</span>
            </div>
        </header>

        <div class="card">
            <h2>🔄 Image Translation Demo</h2>
            <div class="controls">
                <button class="btn" onclick="generateImage()" id="genBtn">
                    🎲 Generate New Sample
                </button>
                <label>Size: <select id="size"><option value="128">128×128</option>
                    <option value="256" selected>256×256</option></select></label>
                <label>Seed: <input type="number" id="seed" value="42" min="0" max="1000"></label>
            </div>
            <div class="loading" id="loading"><div class="spinner"></div>
                <p>Generating with Attention U-Net...</p></div>
            <div class="image-container" id="result">
                <p style="color: #999;">Click "Generate New Sample" to see high-accuracy translation</p>
            </div>
            <div class="metrics" id="metrics" style="display: none;">
                <div class="metric-card"><h3>L1 Loss (MAE)</h3><div class="value" id="l1loss">-</div></div>
                <div class="metric-card"><h3>SSIM</h3><div class="value" id="ssim">-</div></div>
                <div class="metric-card"><h3>MSE</h3><div class="value" id="mse">-</div></div>
            </div>
        </div>

        <div class="card">
            <h2>🏗️ High-Accuracy Architecture</h2>
            <div class="info-grid">
                <div class="info-card">
                    <h4>🧠 DeepResUNet Generator</h4>
                    <ul>
                        <li>9 Residual blocks in bottleneck</li>
                        <li>1024 feature channels</li>
                        <li>Attention gates at each skip</li>
                        <li>Instance normalization</li>
                        <li>Tanh output for HU values</li>
                    </ul>
                </div>
                <div class="info-card">
                    <h4>🔍 Multi-Scale Discriminator</h4>
                    <ul>
                        <li>2-scale PatchGAN</li>
                        <li>64-512 feature channels</li>
                        <li>Catches artifacts at all scales</li>
                        <li>LSGAN for stability</li>
                    </ul>
                </div>
                <div class="info-card">
                    <h4>📊 Advanced Loss Functions</h4>
                    <ul>
                        <li>Adversarial Loss (MSE-LSGAN)</li>
                        <li>L1 Loss (pixel accuracy)</li>
                        <li>SSIM Loss (structural)</li>
                        <li>Perceptual Loss (VGG-19)</li>
                    </ul>
                </div>
                <div class="info-card">
                    <h4>✨ Key Improvements</h4>
                    <ul>
                        <li>Attention focuses on organs</li>
                        <li>Residual connections</li>
                        <li>Multi-scale realism</li>
                        <li>High-level feature matching</li>
                    </ul>
                </div>
            </div>
        </div>

        <div class="card">
            <h2>📈 Accuracy Comparison</h2>
            <div class="info-grid">
                <div class="feature-box">
                    <h4>Basic Pix2Pix (Original)</h4>
                    <p>Standard U-Net + PatchGAN with only L1 + Adversarial loss. 
                    Struggles with fine details and anatomical accuracy.</p>
                </div>
                <div class="feature-box">
                    <h4>SCMIA Pro (This Version)</h4>
                    <p>Attention gates + Multi-scale discriminator + SSIM + Perceptual loss.
                    Superior anatomical preservation and realistic CT Hounsfield units.</p>
                </div>
            </div>
        </div>

        <footer>
            <p>High-Accuracy Medical Imaging AI | <a href="https://github.com/Sudhanshu1304/SCMIA">GitHub</a></p>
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
                    result.innerHTML = `<img src="data:image/png;base64,${data.image}" alt="MRI to CT">`;
                    document.getElementById('l1loss').textContent = data.l1.toFixed(4);
                    document.getElementById('ssim').textContent = data.ssim.toFixed(4);
                    document.getElementById('mse').textContent = data.mse.toFixed(4);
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
        
        # Generate realistic medical images
        mri_np = generate_realistic_mri(size=size, seed=seed)
        ct_true_np = generate_realistic_ct(mri_np, seed=seed, size=size)
        
        # Convert to tensors
        mri_tensor = torch.from_numpy(mri_np).float().unsqueeze(0).unsqueeze(0).to(device)
        ct_true_tensor = torch.from_numpy(ct_true_np).float().unsqueeze(0).unsqueeze(0).to(device)
        
        # Model inference
        _, metrics = model.evaluate(mri_tensor, ct_true_tensor)
        
        # Create comparison image
        img_base64 = create_comparison_image(mri_tensor, ct_true_tensor, 
                                           model.generator(mri_tensor), metrics)
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'l1': metrics['l1'],
            'ssim': metrics['ssim'],
            'mse': metrics['mse']
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    print("Initializing SCMIA Pro (High-Accuracy Model)...")
    init_model()
    print(f"Model loaded on {device}")
    print("Architecture: DeepResUNet + Multi-scale Discriminator + SSIM + Perceptual Loss")
    print("Starting web server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
