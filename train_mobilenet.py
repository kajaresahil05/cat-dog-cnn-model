import os
import random
import shutil

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ============================================================
# CONFIGURATION
# ============================================================

CAT_DIR = "Cat"
DOG_DIR = "Dog"

CLEAN_DIR = "cleaned_dataset"

MODEL_DIR = "backend/model"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "cat_dog_mobilenet.keras"
)

IMG_SIZE = 224

BATCH_SIZE = 32

EPOCHS = 15

VALIDATION_SPLIT = 0.20

SEED = 42


# ============================================================
# SETUP
# ============================================================

random.seed(SEED)

np.random.seed(SEED)

tf.random.set_seed(SEED)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 70)

print(
    "          🐱🐶 CAT vs DOG - MobileNetV2"
)

print("=" * 70)

print(
    "\nCreating clean RGB JPEG dataset..."
)


# ============================================================
# CLEAN DATASET FUNCTION
# ============================================================

def clean_dataset(source_dir, destination_dir):

    os.makedirs(
        destination_dir,
        exist_ok=True
    )

    valid_images = []

    skipped = 0

    extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    )

    files = os.listdir(
        source_dir
    )

    print(
        f"\nProcessing: {source_dir}"
    )

    for index, filename in enumerate(files, 1):

        if not filename.lower().endswith(
            extensions
        ):
            continue

        source_path = os.path.join(
            source_dir,
            filename
        )

        output_name = (
            f"{index:06d}.jpg"
        )

        output_path = os.path.join(
            destination_dir,
            output_name
        )

        try:

            # ------------------------------------------------
            # Open image using PIL.
            #
            # PIL identifies the ACTUAL file format,
            # not the extension.
            # ------------------------------------------------

            with Image.open(
                source_path
            ) as image:

                # Force complete image loading

                image.load()

                # Convert every image to RGB

                image = image.convert(
                    "RGB"
                )

                # Save as genuine JPEG

                image.save(
                    output_path,
                    "JPEG",
                    quality=95
                )

            valid_images.append(
                output_path
            )

        except Exception as e:

            skipped += 1

            print(
                f"⚠️ Skipping: {source_path}"
            )

        # Progress every 1000 images

        if index % 1000 == 0:

            print(
                f"Processed {index} images..."
            )

    print(
        f"Valid images   : {len(valid_images)}"
    )

    print(
        f"Skipped images : {skipped}"
    )

    return valid_images


# ============================================================
# CREATE CLEAN DIRECTORIES
# ============================================================

clean_cat_dir = os.path.join(
    CLEAN_DIR,
    "Cat"
)

clean_dog_dir = os.path.join(
    CLEAN_DIR,
    "Dog"
)


# ============================================================
# CLEAN CAT DATASET
# ============================================================

cat_images = clean_dataset(
    CAT_DIR,
    clean_cat_dir
)


# ============================================================
# CLEAN DOG DATASET
# ============================================================

dog_images = clean_dataset(
    DOG_DIR,
    clean_dog_dir
)


# ============================================================
# DATASET SUMMARY
# ============================================================

print("\n" + "-" * 70)

print(
    f"🐱 Clean Cat images : {len(cat_images)}"
)

print(
    f"🐶 Clean Dog images : {len(dog_images)}"
)

total_images = (
    len(cat_images)
    +
    len(dog_images)
)

print(
    f"📊 Total images     : {total_images}"
)

print("-" * 70)


# ============================================================
# CHECK DATASET
# ============================================================

if len(cat_images) == 0:

    raise ValueError(
        "No valid Cat images available."
    )

if len(dog_images) == 0:

    raise ValueError(
        "No valid Dog images available."
    )


# ============================================================
# SHUFFLE
# ============================================================

random.shuffle(
    cat_images
)

random.shuffle(
    dog_images
)


# ============================================================
# LABELS
#
# Cat = 0
# Dog = 1
# ============================================================

all_images = (
    cat_images
    +
    dog_images
)

all_labels = (
    [0] * len(cat_images)
    +
    [1] * len(dog_images)
)


# ============================================================
# SHUFFLE IMAGE/LABEL PAIRS
# ============================================================

combined = list(
    zip(
        all_images,
        all_labels
    )
)

random.shuffle(
    combined
)

all_images, all_labels = zip(
    *combined
)

all_images = list(
    all_images
)

all_labels = list(
    all_labels
)


# ============================================================
# DATASET SPLIT
# ============================================================

dataset_size = len(
    all_images
)

validation_size = int(
    dataset_size
    * VALIDATION_SPLIT
)

train_size = (
    dataset_size
    -
    validation_size
)


print("\nDataset split:")

print(
    f"Training images   : {train_size}"
)

print(
    f"Validation images : {validation_size}"
)


# ============================================================
# CREATE TF DATASET
# ============================================================

print(
    "\nCreating TensorFlow dataset..."
)

dataset = tf.data.Dataset.from_tensor_slices(
    (
        all_images,
        all_labels
    )
)


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(path, label):

    image = tf.io.read_file(
        path
    )

    # IMPORTANT:
    # All files in cleaned_dataset are now
    # guaranteed to be real JPEG files.

    image = tf.io.decode_jpeg(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        [
            IMG_SIZE,
            IMG_SIZE
        ]
    )

    image = preprocess_input(
        image
    )

    return image, label


# ============================================================
# MAP IMAGE LOADING
# ============================================================

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ============================================================
# TRAIN / VALIDATION
# ============================================================

train_dataset = dataset.take(
    train_size
)

validation_dataset = dataset.skip(
    train_size
)


# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(

    [

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.10
        ),

        layers.RandomZoom(
            0.10
        ),

        layers.RandomContrast(
            0.10
        )

    ],

    name="data_augmentation"

)


# ============================================================
# LOAD MOBILENETV2
# ============================================================

print("\n" + "=" * 70)

print(
    "Loading pretrained MobileNetV2..."
)

print("=" * 70)


base_model = MobileNetV2(

    input_shape=(
        IMG_SIZE,
        IMG_SIZE,
        3
    ),

    include_top=False,

    weights="imagenet"

)


print(
    "✅ MobileNetV2 loaded successfully."
)


# ============================================================
# FREEZE BASE MODEL
# ============================================================

base_model.trainable = False


# ============================================================
# BUILD MODEL
# ============================================================

inputs = layers.Input(
    shape=(
        IMG_SIZE,
        IMG_SIZE,
        3
    )
)


x = data_augmentation(
    inputs
)


x = base_model(
    x,
    training=False
)


x = layers.GlobalAveragePooling2D()(
    x
)


x = layers.Dropout(
    0.30
)(
    x
)


x = layers.Dense(
    128,
    activation="relu"
)(
    x
)


x = layers.Dropout(
    0.20
)(
    x
)


outputs = layers.Dense(
    1,
    activation="sigmoid"
)(
    x
)


model = models.Model(
    inputs,
    outputs
)


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy"
    ]

)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\nModel architecture:\n")

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=3,

    restore_best_weights=True,

    verbose=1

)


checkpoint = ModelCheckpoint(

    MODEL_PATH,

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)


# ============================================================
# PREPARE TRAINING DATA
# ============================================================

train_dataset = (

    train_dataset

    .shuffle(
        1000,
        seed=SEED,
        reshuffle_each_iteration=True
    )

    .batch(
        BATCH_SIZE
    )

    .prefetch(
        tf.data.AUTOTUNE
    )

)


# ============================================================
# PREPARE VALIDATION DATA
# ============================================================

validation_dataset = (

    validation_dataset

    .batch(
        BATCH_SIZE
    )

    .prefetch(
        tf.data.AUTOTUNE
    )

)


# ============================================================
# TRAINING INFORMATION
# ============================================================

print("\n" + "=" * 70)

print(
    "             🚀 STARTING TRAINING"
)

print("=" * 70)

print()

print(
    f"Maximum epochs  : {EPOCHS}"
)

print(
    f"Batch size      : {BATCH_SIZE}"
)

print(
    f"Image size      : {IMG_SIZE}x{IMG_SIZE}"
)

print(
    "Base model      : MobileNetV2"
)

print(
    "Pretrained      : ImageNet"
)

print(
    "Transfer learn  : YES"
)

print(
    f"Training images : {train_size}"
)

print(
    f"Validation      : {validation_size}"
)

print()

print(
    "Training progress:\n"
)


# ============================================================
# TRAIN
# ============================================================

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS,

    callbacks=[
        early_stopping,
        checkpoint
    ],

    verbose=1

)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)

print(
    "Loading best saved model..."
)

print("=" * 70)


model = tf.keras.models.load_model(
    MODEL_PATH
)


print(
    "✅ Best model loaded."
)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    MODEL_PATH
)


# ============================================================
# HISTORY
# ============================================================

train_accuracy = history.history[
    "accuracy"
]

val_accuracy = history.history[
    "val_accuracy"
]

train_loss = history.history[
    "loss"
]

val_loss = history.history[
    "val_loss"
]


# ============================================================
# BEST VALIDATION ACCURACY
# ============================================================

best_val_accuracy = max(
    val_accuracy
)

best_epoch = (
    val_accuracy.index(
        best_val_accuracy
    )
    + 1
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)

print(
    "                 📊 TRAINING RESULTS"
)

print("=" * 70)

print()

print(
    f"Final training accuracy   : "
    f"{train_accuracy[-1] * 100:.2f}%"
)

print(
    f"Final validation accuracy : "
    f"{val_accuracy[-1] * 100:.2f}%"
)

print(
    f"Best validation accuracy  : "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Best epoch                : "
    f"{best_epoch}"
)

print(
    f"Final training loss       : "
    f"{train_loss[-1]:.4f}"
)

print(
    f"Final validation loss     : "
    f"{val_loss[-1]:.4f}"
)


# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    range(
        1,
        len(train_accuracy) + 1
    ),
    train_accuracy,
    label="Training Accuracy"
)

plt.plot(
    range(
        1,
        len(val_accuracy) + 1
    ),
    val_accuracy,
    label="Validation Accuracy"
)

plt.title(
    "MobileNetV2 Training and Validation Accuracy"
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

plt.tight_layout()

plt.savefig(
    "mobilenet_accuracy.png",
    dpi=150
)

plt.close()


# ============================================================
# LOSS GRAPH
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.plot(
    range(
        1,
        len(train_loss) + 1
    ),
    train_loss,
    label="Training Loss"
)

plt.plot(
    range(
        1,
        len(val_loss) + 1
    ),
    val_loss,
    label="Validation Loss"
)

plt.title(
    "MobileNetV2 Training and Validation Loss"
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

plt.tight_layout()

plt.savefig(
    "mobilenet_loss.png",
    dpi=150
)

plt.close()


# ============================================================
# CLASS NAMES
# ============================================================

with open(
    "mobilenet_class_names.txt",
    "w"
) as f:

    f.write("Cat\n")

    f.write("Dog\n")


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)

print(
    "                 🎉 TRAINING COMPLETE"
)

print("=" * 70)

print()

print(
    "Generated files:"
)

print(
    f"✅ {MODEL_PATH}"
)

print(
    "✅ mobilenet_accuracy.png"
)

print(
    "✅ mobilenet_loss.png"
)

print(
    "✅ mobilenet_class_names.txt"
)

print()

print(
    "Clean dataset:"
)

print(
    f"✅ {CLEAN_DIR}/Cat"
)

print(
    f"✅ {CLEAN_DIR}/Dog"
)

print()

print("=" * 70)

print(
    "🐱🐶 MobileNetV2 Cat/Dog classifier is ready!"
)

print("=" * 70)