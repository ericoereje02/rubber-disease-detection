from flask import Flask, request, jsonify
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

model = load_model(r"C:\Users\ereje\Documents\Ryan\rubber_leaf_efficientnetb1_final - Copy.keras")

class_names = [
    "Corynespora_leaf_spot",
    "Colletotrichum_leaf_fall",
    "Algal_leaf_spot"
]

IMG_SIZE = 240  # MUST match training

# ==========================================================
# PREPROCESS IMAGE (MATCH TRAINING EXACTLY)
# ==========================================================

def preprocess_image(image):
    # Resize to 240x240
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to float32
    image = image.astype(np.float32)

    # EfficientNet preprocessing
    image = preprocess_input(image)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image

# ==========================================================
# SEVERITY ESTIMATION
# ==========================================================

def estimate_severity(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_lesion = np.array([10, 50, 50])
    upper_lesion = np.array([35, 255, 255])

    lesion_mask = cv2.inRange(hsv, lower_lesion, upper_lesion)

    lesion_area = np.count_nonzero(lesion_mask)
    total_area = image.shape[0] * image.shape[1]

    lesion_percent = (lesion_area / total_area) * 100

    if lesion_percent < 10:
        severity = "Mild"
    elif lesion_percent < 30:
        severity = "Moderate"
    else:
        severity = "Severe"

    return severity, round(lesion_percent, 2)

# ==========================================================
# HOME ROUTE
# ==========================================================

@app.route("/", methods=["GET"])
def home():
    return "Rubber Leaf Disease API Running"

# ==========================================================
# PREDICTION ROUTE
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]

        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Invalid image"}), 400

        # Preprocess
        processed = preprocess_image(image)

        # Debug (VERY IMPORTANT)
        print("Model expects:", model.input_shape)
        print("Processed shape:", processed.shape)

        # Prediction
        prediction = model.predict(processed)
        idx = int(np.argmax(prediction))
        confidence = float(prediction[0][idx] * 100)

        # Severity
        severity, lesion_percent = estimate_severity(image)

        return jsonify({
            "disease": class_names[idx],
            "confidence": round(confidence, 2),
            "severity": severity,
            "lesion_area_percent": lesion_percent
        })

    except Exception as e:
        print("SERVER ERROR:", str(e))
        return jsonify({"error": str(e)}), 500

# ==========================================================
# RUN SERVER
# ==========================================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)