from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
import json
import os
import secrets
import threading
import io
import hmac
from collections import deque
import cv2
import numpy as np
from reportlab.pdfgen import canvas as pdf_canvas
from kolam_engine import generate, validate_generated, recognize_image, reconstruct

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 12 * 1024 * 1024
_recent_fingerprints = set()
_recent_order = deque()
_recent_lock = threading.Lock()


@app.before_request
def protect_archive_writes():
    if request.endpoint not in {'save_kolam', 'delete_kolam'}:
        return None
    token = os.environ.get('KOLAM_WRITE_TOKEN')
    if token:
        supplied = request.headers.get('X-Kolam-Write-Token', '')
        if not hmac.compare_digest(token, supplied):
            return jsonify({"error": "Write token required"}), 403
    elif request.remote_addr not in {'127.0.0.1', '::1'}:
        return jsonify({"error": "Archive writes are local-only"}), 403
    return None

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/search", methods=["POST"])
def search():
    kolam_name = request.form.get("kolam_name")
    # Redirect to the gallery page with the search term
    return redirect(url_for('gallery', name=kolam_name))

@app.route("/gallery")
def gallery():
    name_query = request.args.get("name")
    rows_query = request.args.get("rows")
    cols_query = request.args.get("cols")

    with open("kolams.json") as f:
        all_kolams = json.load(f)

    matching_kolams = []
    if name_query:
        matching_kolams = [k for k in all_kolams if name_query.lower() in k.get("kolam_name", "").lower()]
    elif rows_query and cols_query:
        try:
            grid_to_match = [int(rows_query), int(cols_query)]
        except ValueError:
            return jsonify({"error": "Rows and columns must be integers"}), 400
        matching_kolams = [k for k in all_kolams if k.get("grid_size") == grid_to_match]

    return render_template("gallery.html", kolams=matching_kolams)

@app.route("/draw")
def draw():
    # This page will render animation
    return render_template("draw.html")

@app.route("/api/get_kolam")
def get_kolam():
    kolam_name = request.args.get("kolam_name")
    if kolam_name:
        with open("kolams.json") as f:
            kolams=json.load(f)
        for kolam in kolams:
            if kolam.get("kolam_name").lower() == kolam_name.lower():
                return jsonify(kolam)
        return jsonify({"error": f"No Kolam found with name '{kolam_name}'"}), 404

    rows = request.args.get("rows")
    cols = request.args.get("cols")
    if rows and cols:
        try:
            rows = int(rows)
            cols = int(cols)
        except ValueError:
            return jsonify({"error": "Rows and columns must be integers"}), 400
        with open("kolams.json") as f:
            kolams=json.load(f)
        for kolam in kolams:
            if kolam.get("grid_size") == [rows, cols]:
                return jsonify(kolam)
        return jsonify({"error": f"No Kolam found for a {rows}x{cols} grid"}), 404
    
    return jsonify({"error": "Invalid parameters"}), 400

#the drawing in canvas
@app.route("/create")
def create():
    return render_template("create.html")


@app.route("/api/save_kolam", methods=["POST"])
def save_kolam():
    kolam = request.get_json(silent=True)
    if not isinstance(kolam, dict) or not isinstance(kolam.get('kolam_name'), str) or not kolam['kolam_name'].strip() or len(kolam['kolam_name']) > 120 or not isinstance(kolam.get('shapes'), list) or len(kolam['shapes']) > 5000:
        return jsonify({"error": "Expected a named design with at most 5000 shapes"}), 400
    data = []

    # Read existing JSON
    try:
        with open("kolams.json", "r") as f:
            # Handle empty file case
            content = f.read()
            if content:
                data = json.loads(content)
    except (FileNotFoundError, json.JSONDecodeError):
        pass # If file doesn't exist or is invalid, start with an empty list

    # Check if a kolam with the same name exists to update it, otherwise append.
    found = False
    for i, existing_kolam in enumerate(data):
        if existing_kolam.get("kolam_name") == kolam.get("kolam_name"):
            data[i] = kolam # Update existing kolam
            found = True
            break
    
    if not found:
        # Append new design if name is unique
        data.append(kolam)

    with open("kolams.json", "w") as f:
        json.dump(data, f, indent=2)

    return jsonify({"status": "success", "message": "Kolam saved!"})

@app.route("/api/delete_kolam", methods=["POST"])
def delete_kolam():
    delete_request = request.get_json(silent=True)
    if not isinstance(delete_request, dict):
        return jsonify({"error": "Expected a design name"}), 400
    kolam_to_delete = delete_request.get("kolam_name")

    if not kolam_to_delete:
        return jsonify({"status": "error", "message": "Kolam name not provided."}), 400

    data = []
    try:
        with open("kolams.json", "r") as f:
            content = f.read()
            if content:
                data = json.loads(content)
    except (FileNotFoundError, json.JSONDecodeError):
        return jsonify({"status": "error", "message": "Kolam file not found or is corrupted."}), 500

    original_length = len(data)
    # Create a new list excluding the kolam to be deleted (case-insensitive)
    new_data = [k for k in data if k.get("kolam_name", "").lower() != kolam_to_delete.lower()]

    with open("kolams.json", "w") as f:
        json.dump(new_data, f, indent=2)

    if len(new_data) < original_length:
        return jsonify({"status": "success", "message": f"Kolam '{kolam_to_delete}' has been deleted."})
    else:
        return jsonify({"status": "not_found", "message": f"Kolam '{kolam_to_delete}' not found."})

@app.route('/upload')
def upload_page():
    """Renders the page for users to upload an image."""
    return render_template('image_upload.html')

@app.route('/image-draw')
def image_draw_page():
    """Renders the page to draw the kolam generated from an image."""
    return render_template('image_draw.html')

@app.route('/api/process_image', methods=['POST'])
def process_image():
    """Return an honest classical-CV baseline and visual contour approximation."""
    if 'image' not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No image selected"}), 400

    try:
        result = recognize_image(file.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    result["kolam_name"] = f"From {file.filename[:80]}"
    return jsonify(result)


@app.route('/api/generate', methods=['POST'])
def generate_kolam():
    data = request.get_json(silent=True) or {}
    try:
        design = None
        for _ in range(12):
            seed = data.get('seed') if data.get('seed') is not None else secrets.randbits(63)
            candidate = generate(data.get('rows'), data.get('cols'), data.get('symmetry', 'none'),
                                 data.get('complexity', .65), seed, data.get('loops', 'multiple'))
            fingerprint = candidate['engine']['fingerprint']
            with _recent_lock:
                if data.get('seed') is not None or fingerprint not in _recent_fingerprints:
                    design = candidate
                    _recent_fingerprints.add(fingerprint)
                    _recent_order.append(fingerprint)
                    if len(_recent_order) > 1000:
                        _recent_fingerprints.discard(_recent_order.popleft())
                    break
        if design is None:
            return jsonify({"error": "Could not find a new pattern for these settings"}), 409
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 422
    return jsonify({"design": design, "analysis": validate_generated(design)})


@app.route('/api/analyze', methods=['POST'])
def analyze_kolam():
    design = request.get_json(silent=True)
    if not isinstance(design, dict):
        return jsonify({"error": "Expected a design object"}), 400
    try:
        return jsonify(validate_generated(design))
    except (ValueError, TypeError, KeyError, IndexError):
        return jsonify({"error": "Malformed design"}), 400


@app.route('/api/reconstruct', methods=['POST'])
def reconstruct_kolam():
    design = request.get_json(silent=True)
    if not isinstance(design, dict):
        return jsonify({"error": "Expected a design object"}), 400
    try:
        return jsonify(reconstruct(design))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return jsonify({"error": str(exc)}), 422


@app.route('/api/export/<format_name>', methods=['POST'])
def export_kolam(format_name):
    if format_name not in {'svg', 'png', 'pdf'}:
        return jsonify({"error": "Unsupported format"}), 404
    design = request.get_json(silent=True)
    if not isinstance(design, dict):
        return jsonify({"error": "Expected a design object"}), 400
    try:
        report = validate_generated(design)
        if not report['valid']:
            return jsonify({"error": "Design is invalid", "violations": report['violations']}), 422
        rows, cols = design['grid_size']
        width, height = (cols + 1) * 48, (rows + 1) * 48
        dots = [s for s in design['shapes'] if s.get('type') == 'dot']
        paths = [s for s in design['shapes'] if s.get('type') == 'path']
        if format_name == 'svg':
            items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
                     f'<rect width="{width}" height="{height}" fill="#101019"/>']
            items += [f'<circle cx="{int(d["x"])}" cy="{int(d["y"])}" r="3" fill="#e8a85b"/>' for d in dots]
            for path in paths:
                points = ' '.join(f'{int(p["x"])},{int(p["y"])}' for p in path['points'])
                items.append(f'<polygon points="{points}" fill="none" stroke="#f7efe7" stroke-width="3" stroke-linejoin="round"/>')
            items.append('</svg>')
            payload = ''.join(items).encode()
            mime = 'image/svg+xml'
        elif format_name == 'png':
            image = np.full((height * 2, width * 2, 3), (25, 16, 16), np.uint8)
            for dot in dots:
                cv2.circle(image, (int(dot['x'] * 2), int(dot['y'] * 2)), 6, (91, 168, 232), -1)
            for path in paths:
                points = np.array([(int(p['x'] * 2), int(p['y'] * 2)) for p in path['points']], np.int32)
                cv2.polylines(image, [points], True, (231, 239, 247), 6, cv2.LINE_AA)
            ok, buffer = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('PNG encoding failed')
            payload, mime = buffer.tobytes(), 'image/png'
        else:
            stream = io.BytesIO()
            pdf = pdf_canvas.Canvas(stream, pagesize=(width, height))
            pdf.setFillColorRGB(16/255, 16/255, 25/255)
            pdf.rect(0, 0, width, height, fill=1, stroke=0)
            pdf.setFillColorRGB(232/255, 168/255, 91/255)
            for dot in dots:
                pdf.circle(dot['x'], height - dot['y'], 3, fill=1, stroke=0)
            pdf.setStrokeColorRGB(247/255, 239/255, 231/255)
            pdf.setLineWidth(3)
            for path in paths:
                polygon = pdf.beginPath()
                polygon.moveTo(path['points'][0]['x'], height - path['points'][0]['y'])
                for point in path['points'][1:]:
                    polygon.lineTo(point['x'], height - point['y'])
                polygon.close()
                pdf.drawPath(polygon, fill=0, stroke=1)
            pdf.showPage()
            pdf.save()
            payload, mime = stream.getvalue(), 'application/pdf'
    except (ValueError, TypeError, KeyError, IndexError):
        return jsonify({"error": "Malformed design"}), 400
    return send_file(io.BytesIO(payload), mimetype=mime, as_attachment=True,
                     download_name=f'kolam.{format_name}')

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
