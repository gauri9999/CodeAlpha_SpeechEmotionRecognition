
import os
import glob
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from audio_features import extract_features


# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

DATASET_PATH = "dataset/RAVDESS"


EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


# Create Models Folder
os.makedirs("models", exist_ok=True)


# Load Dataset
def load_dataset():

    features = []
    labels = []
    actors = []

    audio_files = glob.glob(
        os.path.join(DATASET_PATH, "Actor_*", "*.wav")
    )

    print("Total Audio Files:", len(audio_files))

    for file_path in audio_files:

        filename = os.path.basename(file_path)
        parts = filename.split("-")

        if len(parts) != 7:
            continue

        emotion_code = parts[2]

        actor_id = os.path.basename(
            os.path.dirname(file_path)
        )

        if emotion_code not in EMOTIONS:
            continue

        mfcc = extract_features(file_path)

        if mfcc is not None:
            features.append(mfcc)
            labels.append(EMOTIONS[emotion_code])
            actors.append(actor_id)

    return (
        np.array(features),
        np.array(labels),
        np.array(actors)
    )


# Load Dataset
print("\nLoading RAVDESS Dataset...")

X, y, groups = load_dataset()

if len(X) == 0:
    raise ValueError("No audio files found. Check dataset folder.")

print("Features Shape:", X.shape)
print("Labels Shape:", y.shape)
print("Unique Actors:", len(np.unique(groups)))


# Encode Labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nEmotion Classes:", encoder.classes_)


# CNN Input Shape
X = X[..., np.newaxis]


# First Split: Training + Validation and Testing
test_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_val_idx, test_idx = next(
    test_splitter.split(X, y_encoded, groups=groups)
)


# Second Split: Training and Validation
val_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_relative_idx, val_relative_idx = next(
    val_splitter.split(
        X[train_val_idx],
        y_encoded[train_val_idx],
        groups=groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_relative_idx]
val_idx = train_val_idx[val_relative_idx]


# Prepare Data
X_train = X[train_idx]
X_val = X[val_idx]
X_test = X[test_idx]

y_train = y_encoded[train_idx]
y_val = y_encoded[val_idx]
y_test = y_encoded[test_idx]


# Actor Information
print("\nTraining Actors:", np.unique(groups[train_idx]))
print("Validation Actors:", np.unique(groups[val_idx]))
print("Testing Actors:", np.unique(groups[test_idx]))

print("\nTraining Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))


# Check Class Distribution
print("\nTraining Class Counts:")
print(np.bincount(y_train, minlength=len(encoder.classes_)))

print("\nValidation Class Counts:")
print(np.bincount(y_val, minlength=len(encoder.classes_)))

print("\nTesting Class Counts:")
print(np.bincount(y_test, minlength=len(encoder.classes_)))


# Calculate Class Weights
class_labels = np.unique(y_train)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=class_labels,
    y=y_train
)

class_weights = dict(
    zip(class_labels, class_weights_array)
)

print("\nCalculated Class Weights:")
print(class_weights)


# CNN Model
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(40, 174, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        128, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        len(encoder.classes_),
        activation="softmax"
    )
])


# Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("\nCNN Model Summary:")
model.summary()


# Training Callbacks
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_speech_emotion_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]


# Train Model
print("\nStarting Class-Weighted Actor-Wise Training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1
)


# ==============================
# TRAINING ACCURACY GRAPH
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Speech Emotion Recognition - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("models/training_accuracy.png")
plt.close()


# ==============================
# TRAINING LOSS GRAPH
# ==============================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Speech Emotion Recognition - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("models/training_loss.png")
plt.close()


print("\nTraining Graphs Saved Successfully!")


# Load Best Model
print("\nLoading Best Model...")

model = tf.keras.models.load_model(
    "models/best_speech_emotion_model.keras"
)


# Evaluate Model
print("\nEvaluating Class-Weighted Model...")

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Loss:", loss)
print("Actor-Wise Test Accuracy:", accuracy * 100, "%")


# Predictions
y_pred = np.argmax(
    model.predict(X_test, verbose=0),
    axis=1
)


# Predicted Class Distribution
print("\nPredicted Class Counts:")

print(
    np.bincount(
        y_pred,
        minlength=len(encoder.classes_)
    )
)


# Classification Report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))


# ==============================
# CONFUSION MATRIX GRAPH
# ==============================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_))
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=encoder.classes_
)

fig, ax = plt.subplots(figsize=(10, 8))

disp.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation=45,
    colorbar=False
)

plt.title("Speech Emotion Recognition - Confusion Matrix")
plt.tight_layout()

plt.savefig("models/confusion_matrix.png")
plt.close()


print("\nConfusion Matrix Graph Saved Successfully!")


# Save Final Model and Labels
model.save("models/speech_emotion_model.keras")

np.save(
    "models/emotion_labels.npy",
    encoder.classes_
)


print("\nClass-Weighted Model Saved Successfully!")

print("Model Path: models/speech_emotion_model.keras")
print("Labels Path: models/emotion_labels.npy")

print("\nAll Files Generated Successfully!")
