"""
app.py - MediScan AI Flask Application
"""

import os
import uuid
import logging
import tempfile
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit
# Use a temp directory so debug file watchers do not restart the app during upload.
app.config['UPLOAD_FOLDER'] = os.path.join(tempfile.gettempdir(), 'mediscan_uploads')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp', 'pdf'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_image(filepath):
    """Basic image validation."""
    try:
        with Image.open(filepath) as img:
            w, h = img.size
            if w < 50 or h < 50:
                return False, "Image too small (minimum 50×50 pixels)"
            if w > 8000 or h > 8000:
                return False, "Image too large (maximum 8000×8000 pixels)"
        return True, None
    except Exception as e:
        return False, f"Cannot read image: {str(e)}"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/scan', methods=['POST'])
def scan_prescription():
    """Main endpoint: receives image, runs OCR pipeline, returns results."""

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part in request'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': f'File type not allowed. Supported: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400

    # Save file with unique name
    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)

    try:
        file.save(filepath)
        logger.info(f"Saved upload: {unique_filename}")

        # Validate
        valid, err = validate_image(filepath)
        if not valid:
            os.remove(filepath)
            return jsonify({'success': False, 'error': err}), 400

        # Import here to avoid startup delay
        from ocr_engine import process_prescription

        result = process_prescription(filepath)

        if not result['success']:
            return jsonify({
                'success': False,
                'error': result.get('error', 'OCR processing failed')
            }), 500

        return jsonify(result)

    except Exception as e:
        logger.error(f"Scan error: {e}", exc_info=True)
        return jsonify({'success': False, 'error': str(e)}), 500

    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'service': 'MediScan AI'})


@app.errorhandler(413)
def too_large(e):
    return jsonify({'success': False, 'error': 'File too large (max 16 MB)'}), 413


if __name__ == '__main__':
    print("=" * 60)
    print("  MediScan AI — Starting server")
    print("  Open: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
