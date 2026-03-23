"""
Nemotron OCR Backend
--------------------
Matches the exact response format your React Native app expects:
  { success, text, avg_confidence, mode, error }
"""

from flask import Flask, request, jsonify
import os, uuid, base64, traceback
import requests as http_requests

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

NVIDIA_API_URL = "https://ai.api.nvidia.com/v1/cv/nvidia/nemotron-ocr-v1"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")   # ← set in Render dashboard
ALLOWED_EXT    = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_B64_SIZE   = 180_000


def allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/")
def health():
    return jsonify({"status": "ok", "service": "Nemotron OCR Backend"})


@app.route("/ocr", methods=["GET", "POST"])
def ocr():
    if request.method == "GET":
        return jsonify({"status": "ok", "message": "POST an image to use OCR"})

    global NVIDIA_API_KEY
    filepath = None
    try:
        api_key = request.form.get("api_key", "").strip() or NVIDIA_API_KEY
        if not api_key:
            return jsonify({"success": False,
                            "error": "No NVIDIA API key configured."}), 500

        _active_key = api_key

        # ── File validation ───────────────────────────────────────────────────
        file = request.files.get("image")
        if not file:
            return jsonify({"success": False, "error": "No image uploaded"}), 400

        filename = file.filename or ""
        if not allowed(filename):
            # React Native may send no filename — fall back to mimetype
            mime_ext = file.mimetype.split("/")[-1].replace("jpeg", "jpg") if file.mimetype else ""
            if mime_ext not in ALLOWED_EXT:
                return jsonify({"success": False,
                                "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXT)}"}), 400
            ext = mime_ext
        else:
            ext = filename.rsplit(".", 1)[1].lower()

        safe_name = f"{uuid.uuid4().hex}.{ext}"
        filepath  = os.path.join(UPLOAD_FOLDER, safe_name)

        image_bytes = file.read()
        with open(filepath, "wb") as f:
            f.write(image_bytes)

        print(f"\n📥 Received: {filename!r} ({len(image_bytes)/1024:.1f} KB)")

        # ── Size check ────────────────────────────────────────────────────────
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        if len(b64) >= MAX_B64_SIZE:
            return jsonify({"success": False,
                            "error": "Image too large. Select a smaller region."}), 400

        media_type = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"

        # ── Call Nemotron ─────────────────────────────────────────────────────
        payload = {
            "input": [{"type": "image_url", "url": f"data:{media_type};base64,{b64}"}]
        }
        resp = http_requests.post(
            NVIDIA_API_URL,
            headers={"Authorization": f"Bearer {_active_key}", "Accept": "application/json"},
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        raw = resp.json()

        # ── Parse ─────────────────────────────────────────────────────────────
        detections  = raw["data"][0]["text_detections"]
        lines, confidences = [], []

        for d in detections:
            text = d["text_prediction"]["text"].strip()
            conf = d["text_prediction"]["confidence"]
            if text:
                lines.append(text)
                confidences.append(conf)

        if not lines:
            return jsonify({"success": False,
                            "error": "No text detected — try a larger or clearer area"}), 200

        full_text = "\n".join(lines)
        avg_conf  = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

        print(f"✅ Extracted {len(lines)} lines, avg_conf={avg_conf:.3f}")

        return jsonify({
            "success":        True,
            "text":           full_text,
            "avg_confidence": avg_conf,
            "mode":           "printed",
            "region_count":   len(lines),
        })

    except http_requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else 0
        body   = e.response.text[:300] if e.response else str(e)
        print(f"❌ NVIDIA API error {status}: {body}")
        return jsonify({"success": False, "error": f"NVIDIA API error ({status}): {body}"}), 502

    except http_requests.exceptions.Timeout:
        return jsonify({"success": False, "error": "NVIDIA API timed out"}), 504

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400

    except Exception as e:
        print("❌ ERROR:\n", traceback.format_exc())
        return jsonify({"success": False, "error": str(e)}), 500

    finally:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n🚀 Starting on port {port}")
    print(f"   API key: {'✅ set' if NVIDIA_API_KEY else '❌ NOT SET'}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
