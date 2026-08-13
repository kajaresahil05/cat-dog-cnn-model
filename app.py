import os

import cv2
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, jsonify


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)


# ============================================================
# MODEL SETTINGS
# ============================================================

MODEL_PATH = os.path.join(
    "model",
    "cat_dog_cnn.keras"
)

IMAGE_SIZE = 100


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("Loading Cat-Dog CNN model...")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully!")
print("=" * 60)


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# PREDICTION
# ============================================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    # --------------------------------------------------------
    # Check if image was uploaded
    # --------------------------------------------------------

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image was uploaded."
        })


    file = request.files["image"]


    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "Please select an image."
        })


    try:

        # ----------------------------------------------------
        # Read image directly from memory
        # ----------------------------------------------------

        image_bytes = file.read()

        image_array = np.frombuffer(
            image_bytes,
            np.uint8
        )


        img = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )


        if img is None:

            return jsonify({
                "success": False,
                "error": "Invalid or corrupted image."
            })


        # ----------------------------------------------------
        # BGR → RGB
        # ----------------------------------------------------

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # Resize
        # ----------------------------------------------------

        img = cv2.resize(
            img,
            (
                IMAGE_SIZE,
                IMAGE_SIZE
            )
        )


        # ----------------------------------------------------
        # Normalize
        # ----------------------------------------------------

        img = img.astype(
            np.float32
        ) / 255.0


        # ----------------------------------------------------
        # Add batch dimension
        # ----------------------------------------------------

        img = np.expand_dims(
            img,
            axis=0
        )


        # ----------------------------------------------------
        # CNN prediction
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
        # RESPONSE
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
            e
        )


        return jsonify({

            "success": False,

            "error":
                "Prediction failed. Please try another image."

        })


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )