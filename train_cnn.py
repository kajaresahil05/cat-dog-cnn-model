# ============================================================
# CAT-DOG CNN CLASSIFIER
# ============================================================

import os
import cv2
import random
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense
)
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# 1. SETTINGS
# ============================================================

# CHANGE THESE TWO PATHS
CAT_PATH = r"D:\Cat_Dog_CNN\Cat"
DOG_PATH = r"D:\Cat_Dog_CNN\Dog"


# Image size
IMAGE_SIZE = 100

# Number of images to randomly select
NUMBER_OF_CATS = 5000
NUMBER_OF_DOGS = 5000

# Batch size
BATCH_SIZE = 32

# Maximum number of epochs
EPOCHS = 10

# Saved model name
MODEL_PATH = "model/cat_dog_cnn.keras"


# ============================================================
# 2. CHECK TENSORFLOW AND GPU
# ============================================================

print("\n" + "=" * 60)
print("SYSTEM INFORMATION")
print("=" * 60)

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:

    print("GPU detected!")

    for gpu in gpus:
        print(gpu)

else:

    print("No GPU detected.")
    print("Training will run on CPU.")


# ============================================================
# 3. CHECK DATASET FOLDERS
# ============================================================

print("\n" + "=" * 60)
print("CHECKING DATASET")
print("=" * 60)

if not os.path.exists(CAT_PATH):

    raise FileNotFoundError(
        f"Cat folder not found:\n{CAT_PATH}"
    )


if not os.path.exists(DOG_PATH):

    raise FileNotFoundError(
        f"Dog folder not found:\n{DOG_PATH}"
    )


print("Cat folder:", CAT_PATH)
print("Dog folder:", DOG_PATH)


# ============================================================
# 4. GET ALL IMAGE FILENAMES
# ============================================================

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


cat_images = [
    file
    for file in os.listdir(CAT_PATH)
    if file.lower().endswith(valid_extensions)
]


dog_images = [
    file
    for file in os.listdir(DOG_PATH)
    if file.lower().endswith(valid_extensions)
]


print("\nTotal available cat images:", len(cat_images))
print("Total available dog images:", len(dog_images))


# ============================================================
# 5. CHECK WHETHER ENOUGH IMAGES ARE AVAILABLE
# ============================================================

if len(cat_images) < NUMBER_OF_CATS:

    raise ValueError(
        f"Only {len(cat_images)} cat images found, "
        f"but {NUMBER_OF_CATS} are required."
    )


if len(dog_images) < NUMBER_OF_DOGS:

    raise ValueError(
        f"Only {len(dog_images)} dog images found, "
        f"but {NUMBER_OF_DOGS} are required."
    )


# ============================================================
# 6. RANDOMLY SELECT 2000 CATS + 2000 DOGS
# ============================================================

print("\n" + "=" * 60)
print("SELECTING RANDOM IMAGES")
print("=" * 60)

random.seed(42)


selected_cats = random.sample(
    cat_images,
    NUMBER_OF_CATS
)


selected_dogs = random.sample(
    dog_images,
    NUMBER_OF_DOGS
)


print("Selected cats:", len(selected_cats))
print("Selected dogs:", len(selected_dogs))


# ============================================================
# 7. CREATE IMAGE PATHS AND LABELS
# ============================================================

image_paths = []
labels = []


# Cat = 0
for filename in selected_cats:

    image_path = os.path.join(
        CAT_PATH,
        filename
    )

    image_paths.append(image_path)

    labels.append(0)


# Dog = 1
for filename in selected_dogs:

    image_path = os.path.join(
        DOG_PATH,
        filename
    )

    image_paths.append(image_path)

    labels.append(1)


# Convert to NumPy
image_paths = np.array(image_paths)
labels = np.array(labels)


print("\nTotal selected images:", len(image_paths))
print("Cat labels:", np.sum(labels == 0))
print("Dog labels:", np.sum(labels == 1))


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("SPLITTING DATA")
print("=" * 60)


# 80% training
# 20% temporary

X_train, X_temp, Y_train, Y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)


# Split temporary data:
# 50% validation
# 50% testing

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp,
    Y_temp,
    test_size=0.50,
    random_state=42,
    stratify=Y_temp
)


print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))


# ============================================================
# 9. IMAGE LOADING FUNCTION
# ============================================================

def load_image(image_path):

    # Read image
    img = cv2.imread(image_path)

    # Check whether image was loaded
    if img is None:

        print(
            "\nWarning: Could not read:",
            image_path
        )

        return None


    # OpenCV reads BGR
    # Convert BGR → RGB

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )


    # Resize all images to 100 x 100

    img = cv2.resize(
        img,
        (IMAGE_SIZE, IMAGE_SIZE)
    )


    # Convert to float
    # Normalize 0-255 → 0-1

    img = img.astype(
        np.float32
    ) / 255.0


    return img


# ============================================================
# 10. DATA GENERATOR
# ============================================================

class DataGenerator(tf.keras.utils.Sequence):

    def __init__(
        self,
        image_paths,
        labels,
        batch_size=32,
        shuffle=True
    ):

        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Create indexes
        self.indices = np.arange(
            len(self.image_paths)
        )

        # Shuffle initially
        self.on_epoch_end()


    # --------------------------------------------------------
    # Number of batches
    # --------------------------------------------------------

    def __len__(self):

        return int(
            np.ceil(
                len(self.image_paths)
                / self.batch_size
            )
        )


    # --------------------------------------------------------
    # Get one batch
    # --------------------------------------------------------

    def __getitem__(self, index):

        start = (
            index
            * self.batch_size
        )


        end = min(
            (index + 1)
            * self.batch_size,
            len(self.image_paths)
        )


        batch_indices = self.indices[
            start:end
        ]


        X_batch = []
        Y_batch = []


        for i in batch_indices:

            img = load_image(
                self.image_paths[i]
            )


            if img is not None:

                X_batch.append(img)

                Y_batch.append(
                    self.labels[i]
                )


        X_batch = np.array(
            X_batch,
            dtype=np.float32
        )


        Y_batch = np.array(
            Y_batch,
            dtype=np.float32
        )


        return X_batch, Y_batch


    # --------------------------------------------------------
    # Shuffle after every epoch
    # --------------------------------------------------------

    def on_epoch_end(self):

        if self.shuffle:

            np.random.shuffle(
                self.indices
            )


# ============================================================
# 11. CREATE GENERATORS
# ============================================================

print("\n" + "=" * 60)
print("CREATING DATA GENERATORS")
print("=" * 60)


train_generator = DataGenerator(
    X_train,
    Y_train,
    batch_size=BATCH_SIZE,
    shuffle=True
)


validation_generator = DataGenerator(
    X_val,
    Y_val,
    batch_size=BATCH_SIZE,
    shuffle=False
)


test_generator = DataGenerator(
    X_test,
    Y_test,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("Batch size:", BATCH_SIZE)

print(
    "Training batches:",
    len(train_generator)
)

print(
    "Validation batches:",
    len(validation_generator)
)

print(
    "Testing batches:",
    len(test_generator)
)


# ============================================================
# 12. TEST THE GENERATOR
# ============================================================

print("\n" + "=" * 60)
print("TESTING DATA GENERATOR")
print("=" * 60)


X_batch, Y_batch = train_generator[0]


print(
    "Image batch shape:",
    X_batch.shape
)


print(
    "Label batch shape:",
    Y_batch.shape
)


# Expected:
# Image batch shape: (32, 100, 100, 3)
# Label batch shape: (32,)


# ============================================================
# 13. DISPLAY SAMPLE IMAGES
# ============================================================

plt.figure(
    figsize=(10, 10)
)


for i in range(9):

    plt.subplot(
        3,
        3,
        i + 1
    )


    plt.imshow(
        X_batch[i]
    )


    if Y_batch[i] == 0:

        plt.title("Cat")

    else:

        plt.title("Dog")


    plt.axis("off")


plt.tight_layout()

plt.show()


# ============================================================
# 14. CREATE CNN MODEL
# ============================================================

print("\n" + "=" * 60)
print("CREATING CNN MODEL")
print("=" * 60)


model = Sequential([

    # --------------------------------------------------------
    # Convolution Layer 1
    # --------------------------------------------------------

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3
        )
    ),


    # --------------------------------------------------------
    # Pooling Layer 1
    # --------------------------------------------------------

    MaxPooling2D(
        (2, 2)
    ),


    # --------------------------------------------------------
    # Convolution Layer 2
    # --------------------------------------------------------

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),


    # --------------------------------------------------------
    # Pooling Layer 2
    # --------------------------------------------------------

    MaxPooling2D(
        (2, 2)
    ),


    # --------------------------------------------------------
    # Convolution Layer 3
    # --------------------------------------------------------

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),


    # --------------------------------------------------------
    # Pooling Layer 3
    # --------------------------------------------------------

    MaxPooling2D(
        (2, 2)
    ),


    # --------------------------------------------------------
    # Flatten
    # --------------------------------------------------------

    Flatten(),


    # --------------------------------------------------------
    # Fully Connected Layer
    # --------------------------------------------------------

    Dense(
        128,
        activation="relu"
    ),


    # --------------------------------------------------------
    # Output Layer
    # --------------------------------------------------------
    #
    # 0 = Cat
    # 1 = Dog
    #
    # Sigmoid gives probability between 0 and 1.
    # --------------------------------------------------------

    Dense(
        1,
        activation="sigmoid"
    )

])


# ============================================================
# 15. DISPLAY MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# 16. COMPILE MODEL
# ============================================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=[
        "accuracy"
    ]

)


# ============================================================
# 17. EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=3,

    restore_best_weights=True

)


# ============================================================
# 18. CUSTOM TRAINING PROGRESS CALLBACK
# ============================================================

class TrainingProgress(
    tf.keras.callbacks.Callback
):

    def on_train_begin(
        self,
        logs=None
    ):

        self.training_start_time = (
            time.time()
        )


    def on_epoch_begin(
        self,
        epoch,
        logs=None
    ):

        self.epoch_start_time = (
            time.time()
        )


        total_epochs = (
            self.params["epochs"]
        )


        print()
        print()
        print(
            "=" * 70
        )

        print(
            f"STARTING EPOCH "
            f"{epoch + 1}/{total_epochs}"
        )

        print(
            f"Overall progress: "
            f"{(epoch / total_epochs) * 100:.0f}%"
        )

        print(
            "=" * 70
        )


    def on_epoch_end(
        self,
        epoch,
        logs=None
    ):

        if logs is None:

            logs = {}


        total_epochs = (
            self.params["epochs"]
        )


        completed_epochs = (
            epoch + 1
        )


        progress = (
            completed_epochs
            / total_epochs
        ) * 100


        elapsed = (
            time.time()
            - self.epoch_start_time
        )


        print()

        print(
            "=" * 70
        )


        print(
            f"EPOCH "
            f"{completed_epochs}/{total_epochs} "
            f"COMPLETED"
        )


        print(
            f"Overall progress: "
            f"{progress:.0f}%"
        )


        print(
            f"Epoch time: "
            f"{elapsed / 60:.2f} minutes"
        )


        print(
            f"Training Accuracy: "
            f"{logs.get('accuracy', 0):.4f}"
        )


        print(
            f"Training Loss: "
            f"{logs.get('loss', 0):.4f}"
        )


        print(
            f"Validation Accuracy: "
            f"{logs.get('val_accuracy', 0):.4f}"
        )


        print(
            f"Validation Loss: "
            f"{logs.get('val_loss', 0):.4f}"
        )


        print(
            "=" * 70
        )


    def on_train_end(
        self,
        logs=None
    ):

        total_time = (
            time.time()
            - self.training_start_time
        )


        print()
        print()
        print(
            "=" * 70
        )

        print(
            "TRAINING COMPLETED!"
        )

        print(
            f"Total training time: "
            f"{total_time / 60:.2f} minutes"
        )

        print(
            "=" * 70
        )


# Create callback

progress_callback = TrainingProgress()


# ============================================================
# 19. TRAIN MODEL
# ============================================================

print("\n")
print("=" * 70)
print("STARTING CNN TRAINING")
print("=" * 70)


training_start = time.time()


history = model.fit(

    train_generator,

    epochs=EPOCHS,

    validation_data=validation_generator,

    callbacks=[
        early_stopping,
        progress_callback
    ],

    verbose=1

)


training_time = (
    time.time()
    - training_start
)


# ============================================================
# 20. FINAL TRAINING TIME
# ============================================================

print()

print(
    f"Total training time: "
    f"{training_time / 60:.2f} minutes"
)


# ============================================================
# 21. EVALUATE ON TEST DATA
# ============================================================

print("\n" + "=" * 60)
print("TESTING MODEL")
print("=" * 60)


test_loss, test_accuracy = model.evaluate(
    test_generator,
    verbose=1
)


print()

print(
    "Test Loss:",
    test_loss
)


print(
    "Test Accuracy:",
    test_accuracy
)


print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# 22. SAVE TRAINED MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING MODEL")
print("=" * 60)


model.save(
    MODEL_PATH
)


print(
    "Model saved successfully:"
)

print(
    os.path.abspath(
        MODEL_PATH
    )
)


# ============================================================
# 23. SAVE CLASS NAMES
# ============================================================

with open(
    "class_names.txt",
    "w"
) as file:

    file.write("Cat\n")
    file.write("Dog")


print(
    "Class names saved."
)


# ============================================================
# 24. PLOT ACCURACY
# ============================================================

plt.figure(
    figsize=(8, 5)
)


plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)


plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)


plt.title(
    "Cat-Dog CNN Accuracy"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Accuracy"
)


plt.legend()


plt.grid(
    True
)


plt.savefig(
    "accuracy.png",
    dpi=300
)


plt.show()


# ============================================================
# 25. PLOT LOSS
# ============================================================

plt.figure(
    figsize=(8, 5)
)


plt.plot(
    history.history["loss"],
    label="Training Loss"
)


plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)


plt.title(
    "Cat-Dog CNN Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.legend()


plt.grid(
    True
)


plt.savefig(
    "loss.png",
    dpi=300
)


plt.show()


# ============================================================
# 26. FINAL MESSAGE
# ============================================================

print()
print()
print("=" * 70)
print("PROJECT TRAINING FINISHED")
print("=" * 70)

print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print(
    "Saved model: cat_dog_cnn.keras"
)

print(
    "Saved classes: class_names.txt"
)

print(
    "Saved graph: accuracy.png"
)

print(
    "Saved graph: loss.png"
)

print("=" * 70)