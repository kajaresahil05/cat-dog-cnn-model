import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD TRAINED MODEL
# ============================================================

model = tf.keras.models.load_model(
    "model/cat_dog_cnn.keras"
)

print("Model loaded successfully!")


# ============================================================
# 2. IMAGE PATH
# ============================================================

image_path = r"C:\Users\SAHIL KAJARE\Downloads\dog1.jpg"


# ============================================================
# 3. LOAD IMAGE
# ============================================================

img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(
        f"Could not load image:\n{image_path}"
    )


# ============================================================
# 4. CONVERT BGR → RGB
# ============================================================

img_rgb = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# 5. RESIZE IMAGE
# ============================================================

img_resized = cv2.resize(
    img_rgb,
    (100, 100)
)


# ============================================================
# 6. NORMALIZE
# ============================================================

img_normalized = (
    img_resized.astype(
        np.float32
    ) / 255.0
)


# ============================================================
# 7. ADD BATCH DIMENSION
# ============================================================

input_image = np.expand_dims(
    img_normalized,
    axis=0
)


print(
    "Input shape:",
    input_image.shape
)


# ============================================================
# 8. PREDICT
# ============================================================

prediction = model.predict(
    input_image,
    verbose=0
)


probability = float(
    prediction[0][0]
)


# ============================================================
# 9. DETERMINE CLASS
# ============================================================

if probability >= 0.5:

    predicted_class = "Dog"

    confidence = probability * 100

else:

    predicted_class = "Cat"

    confidence = (1 - probability) * 100


# ============================================================
# 10. DISPLAY RESULT
# ============================================================

print()
print("=" * 50)

print(
    "Prediction:",
    predicted_class
)

print(
    f"Confidence: {confidence:.2f}%"
)

print("=" * 50)


# ============================================================
# 11. DISPLAY IMAGE
# ============================================================

plt.imshow(img_rgb)

plt.title(
    f"{predicted_class} "
    f"({confidence:.2f}%)"
)

plt.axis("off")

plt.show()