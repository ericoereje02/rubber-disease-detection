from flask import Flask, request, jsonify
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
import traceback

app = Flask(__name__)

IMG_SIZE = 240

class_names = [
    "Corynespora_leaf_spot",
    "Colletotrichum_leaf_fall",
    "Algal_leaf_spot"
]

# Load model once at startup
print("Loading model...")
model = tf.keras.models.load_model(
    r"C:\Users\ereje\Documents\Ryan\rubber_leaf_efficientnetb1_final.keras"
)
print("Model loaded successfully!")

# ==============================
# IMAGE PREPARATION FUNCTION
# ==============================
def prepare_image(file_storage):
    # Reset pointer just in case
    file_storage.seek(0)

    # Convert file to numpy array
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)

    # Decode image
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image file")

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to match training
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Convert to float32
    img = img.astype(np.float32)

    # EfficientNet normalization
    img = preprocess_input(img)

    # Expand dims
    img = np.expand_dims(img, axis=0)

    return img


# ==============================
# PREDICT ROUTE
# ==============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]

        img = prepare_image(file)

        prediction = model.predict(img, verbose=0)[0]

        predicted_class = int(np.argmax(prediction))
        confidence = float(np.max(prediction) * 100)

        print("Prediction probabilities:", prediction)
        print("Predicted:", class_names[predicted_class])
        print("Confidence:", confidence)

        return jsonify({
            "disease": class_names[predicted_class],
            "confidence": round(confidence, 2),
            "severity": "N/A",
            "lesion_area_percent": 0
        })

    except Exception as e:
        print("ERROR:", traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# ==============================
# RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)