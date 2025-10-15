# run_forearm.py

import os
import zipfile
import subprocess
import shutil
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# --- Configuration for FOREARM project ---
ZIP_FILE = 'MURA-v1.1.zip'
DATA_DIR = 'forearm_dataset'
MODEL_FILE = 'forearm_fracture_model.h5'
APP_SCRIPT = 'app_forearm.py' # <-- Points to the correct app
STUDY_TYPE = 'XR_FOREARM'

def prepare_dataset():
    """Extracts XR_FOREARM images from the ZIP file."""
    final_check_path = os.path.join(DATA_DIR, 'train', 'positive')
    if os.path.exists(final_check_path) and len(os.listdir(final_check_path)) > 0:
        print(f"--- Forearm dataset '{DATA_DIR}' already exists. Skipping extraction. ---")
        return

    print(f"--- Extracting {STUDY_TYPE} images from '{ZIP_FILE}'... ---")
    
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)

    for split in ['train', 'valid']:
        for label in ['positive', 'negative']:
            os.makedirs(os.path.join(DATA_DIR, split, label), exist_ok=True)

    with zipfile.ZipFile(ZIP_FILE, 'r') as z:
        for member in z.infolist():
            if STUDY_TYPE in member.filename and member.filename.endswith('.png') and not member.filename.startswith('__MACOSX/'):
                parts = member.filename.split('/')
                split_type = parts[1] # Should be 'MURA-v1.1/train' or 'MURA-v1.1/valid'
                label_type = 'positive' if 'positive' in parts[4] else 'negative'
                destination_dir = os.path.join(DATA_DIR, split_type.split('/')[-1], label_type)
                
                source = z.open(member)
                target_file_name = os.path.basename(member.filename)
                target_path = os.path.join(destination_dir, target_file_name)
                with open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)
    
    print(f"--- {STUDY_TYPE} data extraction complete. ---")


def train_model():
    """Trains the CNN model on the prepared forearm dataset."""
    print("\n--- Starting Forearm Model Training ---")
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 16
    
    train_datagen = ImageDataGenerator(
        rescale=1./255, rotation_range=20, width_shift_range=0.15,
        height_shift_range=0.15, shear_range=0.15, zoom_range=0.15,
        horizontal_flip=True, fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, 'train'), target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='binary', color_mode='rgb'
    )
    validation_generator = val_datagen.flow_from_directory(
        os.path.join(DATA_DIR, 'valid'), target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='binary', color_mode='rgb'
    )

    base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(512, activation='relu')(x)
    predictions = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    
    callbacks = [
        ModelCheckpoint(MODEL_FILE, monitor='val_accuracy', save_best_only=True, mode='max'),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
    
    model.fit(train_generator, validation_data=validation_generator, epochs=25, callbacks=callbacks)
    print(f"\n--- Training complete. Best forearm model saved to {MODEL_FILE} ---")


if __name__ == "__main__":
    prepare_dataset()

    if not os.path.exists(MODEL_FILE):
        train_model()
    else:
        print(f"\n--- Forearm model '{MODEL_FILE}' found. Skipping training. ---")
    
    print("\n--- Launching the FOREARM Streamlit application... ---")
    subprocess.run(["python", "-m", "streamlit", "run", APP_SCRIPT])

