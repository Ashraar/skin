from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError
import io
import base64
import os
from gemini_integration import GeminiAnalyzer

# --- Optional HEIC/HEIF support (install pillow-heif to enable) ---
HEIF_SUPPORTED = False
try:
    import pillow_heif  # type: ignore
    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except Exception:
    HEIF_SUPPORTED = False
# -----------------------------------------------------------------

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Read Gemini API key from env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
gemini_analyzer = GeminiAnalyzer(GEMINI_API_KEY)

# Global model and labels
model = None
CLASS_LABELS = {
    0: "Melanocytic nevi (nv)",
    1: "Melanoma (mel)",
    2: "Benign keratosis-like lesions (bkl)",
    3: "Basal cell carcinoma (bcc)",
    4: "Actinic keratoses (akiec)",
    5: "Vascular lesions (vasc)",
    6: "Dermatofibroma (df)"
}
NUM_CLASSES = len(CLASS_LABELS)


def load_or_create_model():
    global model
    try:
        model = tf.keras.models.load_model('skin_cancer_model.keras')
        print("Loaded existing model successfully")
    except Exception as e:
        print(f"Model not loaded: {e}. App will run without a trained model.")


def infer_model_input_size():
    default_size = (224, 224)
    if model is None:
        return default_size
    try:
        inp_shape = model.input_shape
        if isinstance(inp_shape, (list, tuple)) and isinstance(inp_shape[0], (list, tuple)):
            inp_shape = inp_shape[0]
        if len(inp_shape) >= 3:
            h = inp_shape[1] if inp_shape[1] is not None else default_size[0]
            w = inp_shape[2] if inp_shape[2] is not None else default_size[1]
            return int(h), int(w)
        return default_size
    except Exception:
        return default_size


def preprocess_image_for_model(pil_img: Image.Image):
    target_h, target_w = infer_model_input_size()
    img = pil_img.convert('RGB').resize((target_w, target_h))
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    mean = np.mean(arr)
    std = np.std(arr)
    if std > 1e-6:
        arr = (arr - mean) / std
    else:
        arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def allowed_file(filename: str):
    base = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}
    heif_exts = {'heic', 'heif'}
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    if ext in base:
        return True
    if ext in heif_exts:
        return True
    return False


def decode_uploaded_image(raw_bytes: bytes, filename: str, mimetype: str) -> Image.Image:
    if not raw_bytes:
        raise ValueError("Empty upload; no bytes received.")

    ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    mime = (mimetype or '').lower()

    # Reject SVG
    if ext == 'svg' or 'svg' in mime:
        raise ValueError("SVG is not supported. Please upload a raster image (JPEG/PNG).")

    # HEIC/HEIF gate
    if (ext in {'heic', 'heif'}) or ('heic' in mime) or ('heif' in mime):
        if not HEIF_SUPPORTED:
            raise ValueError("HEIC/HEIF not supported. Install 'pillow-heif' or upload JPEG/PNG.")

    try:
        bio = io.BytesIO(raw_bytes)
        with Image.open(bio) as img_verify:
            img_verify.verify()
        bio.seek(0)
        img = Image.open(bio).convert('RGB')
        return img
    except UnidentifiedImageError:
        raise ValueError("Unsupported or corrupted image. Please upload a valid JPEG/PNG photo.")
    except OSError as e:
        raise ValueError(f"Image decode error: {str(e)}")


# Load model on startup
load_or_create_model()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Invalid file type'}), 400

    try:
        raw_bytes = file.read()
        pil_img = decode_uploaded_image(raw_bytes, file.filename, getattr(file, 'mimetype', ''))

        # Standardize to JPEG for Gemini
        jpeg_buf = io.BytesIO()
        pil_img.save(jpeg_buf, format='JPEG', quality=90)
        jpeg_bytes = jpeg_buf.getvalue()

        # Base64 for UI
        img_str = base64.b64encode(jpeg_bytes).decode()

        # 1) Cancer-relevance prescreen via Gemini (mandatory gate)
        screen = gemini_analyzer.is_cancer_related_image(jpeg_bytes)

        if not screen.get('is_cancer_related', False):
            zero_probs = {CLASS_LABELS[i]: 0.0 for i in range(NUM_CLASSES)}
            return jsonify({
                'success': True,
                'is_cancer_related': False,
                'screening': {
                    'is_cancer_related': False,
                    'confidence': float(screen.get('confidence', 0.0)),
                    'reason': screen.get('reason', 'Not cancer-related')
                },
                'prediction': {
                    'predicted_class': None,
                    'confidence': 0.0,
                    'class_probabilities': zero_probs
                },
                'gemini_analysis': {
                    'success': False,
                    'analysis': None,
                    'error': 'Skipped AI analysis: image not cancer-related.'
                },
                'image': img_str
            }), 200

        # 2) Cancer-related: require model
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model is not loaded. Place skin_cancer_model.keras before predicting.',
                'is_cancer_related': True
            }), 503

        # 3) Predict
        x = preprocess_image_for_model(pil_img)
        preds = model.predict(x)
        if preds.ndim != 2 or preds.shape[1] != NUM_CLASSES:
            return jsonify({
                'success': False,
                'error': f'Unexpected prediction shape {preds.shape}, expected (*, {NUM_CLASSES}).',
                'is_cancer_related': True
            }), 500

        probs = preds[0].astype(float)
        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        class_probabilities = {CLASS_LABELS[i]: float(probs[i]) for i in range(NUM_CLASSES)}
        prediction_result = {
            'predicted_class': CLASS_LABELS[top_idx],
            'confidence': confidence,
            'class_probabilities': class_probabilities
        }

        # 4) Gemini analysis (only for cancer-related images)
        gemini_result = gemini_analyzer.analyze_skin_lesion(jpeg_bytes, prediction_result)

        return jsonify({
            'success': True,
            'is_cancer_related': True,
            'screening': {
                'is_cancer_related': True,
                'confidence': float(screen.get('confidence', 0.0)),
                'reason': screen.get('reason', 'Cancer-related image detected')
            },
            'prediction': prediction_result,
            'gemini_analysis': gemini_result,
            'image': img_str
        }), 200

    except ValueError as ve:
        return jsonify({'success': False, 'error': str(ve)}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': f'Error processing image: {str(e)}'}), 500


@app.route('/train', methods=['POST'])
def train_model():
    return jsonify({
        'message': 'Model training would be triggered here. In production, run the training script.',
        'note': 'Training requires the HAM10000 dataset and computational resources.'
    })


@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'gemini_available': gemini_analyzer.is_available(),
        'heif_supported': HEIF_SUPPORTED
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
