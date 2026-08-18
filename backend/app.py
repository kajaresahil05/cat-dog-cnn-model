import os

import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

# Allow frontend requests from Vercel
CORS(app)


# ============================================================
# MODEL SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "cat_dog_mobilenet.keras"
)

IMAGE_SIZE = 224


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading Cat-Dog MobileNetV2 model...")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("MobileNetV2 model loaded successfully!")
print("=" * 60)


# ============================================================
# HOME / HEALTH CHECK
# ============================================================

@app.route("/")
def home():

    return jsonify({
        "status": "online",
        "message": "Cat-Dog MobileNetV2 API is running"
    })


# ============================================================
# PREDICTION API
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    # --------------------------------------------------------
    # Check uploaded image
    # --------------------------------------------------------

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image was uploaded."
        }), 400


    file = request.files["image"]


    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "Please select an image."
        }), 400


    try:

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image_bytes = file.read()


        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "The uploaded image is empty."
            }), 400


        image_array = np.frombuffer(
            image_bytes,
            np.uint8
        )


        # ----------------------------------------------------
        # Decode image
        # ----------------------------------------------------

        img = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )


        if img is None:

            return jsonify({
                "success": False,
                "error": "Invalid or corrupted image."
            }), 400


        # ----------------------------------------------------
        # BGR → RGB
        # ----------------------------------------------------

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # Resize to MobileNetV2 input size
        # ----------------------------------------------------

        img = cv2.resize(
            img,
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            ),
            interpolation=cv2.INTER_AREA
        )


        # ----------------------------------------------------
        # Convert to float32
        # ----------------------------------------------------

        img = img.astype(
            np.float32
        )


        # ----------------------------------------------------
        # MobileNetV2 preprocessing
        #
        # Converts pixel values to approximately [-1, 1]
        # ----------------------------------------------------

        img = preprocess_input(
            img
        )


        # ----------------------------------------------------
        # Add batch dimension
        # ----------------------------------------------------

        img = np.expand_dims(
            img,
            axis=0
        )


        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            img,
            verbose=0
        )


        probability = float(
            prediction[0][0]
        )


        # ----------------------------------------------------
        # CLASSIFICATION
        #
        # 0 → Cat
        # 1 → Dog
        # ----------------------------------------------------

        if probability >= 0.5:

            predicted_class = "Dog"

            confidence = (
                probability * 100
            )

        else:

            predicted_class = "Cat"

            confidence = (
                (1 - probability) * 100
            )


        # ----------------------------------------------------
        # RETURN JSON
        # ----------------------------------------------------

        return jsonify({

            "success": True,

            "prediction":
                predicted_class,

            "confidence":
                round(
                    confidence,
                    2
                )

        })


    except Exception as e:

        print(
            "Prediction error:",
            str(e)
        )


        return jsonify({

            "success": False,

            "error":
                "Prediction failed. Please try another image."

        }), 500


# ============================================================
# LOCAL SERVER
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )