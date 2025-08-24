import cv2
import numpy as np
import os
from glob import glob
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dense, GlobalAveragePooling2D, BatchNormalization, Dropout
from tensorflow.keras.regularizers import l2
import gc
import matplotlib.pyplot as plt
from tensorflow.keras import backend as K
from tensorflow.keras.mixed_precision import set_global_policy
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Enable mixed precision
set_global_policy('mixed_float16')

# Clear memory before training
gc.collect()
K.clear_session()

# Set dataset path
DATASET_PATH = 'data\\brain_tumor_dataset'

class DataGenerator(Sequence):
    def __init__(self, image_files, labels, batch_size=4, dim=(64, 64), augment=False, **kwargs):
        super().__init__(**kwargs)
        self.image_files = image_files
        self.labels = labels
        self.batch_size = batch_size
        self.dim = dim
        self.augment = augment
        self.datagen = ImageDataGenerator(
            rotation_range=50,
            zoom_range=0.4,
            width_shift_range=0.4,
            height_shift_range=0.4,
            shear_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.7, 1.3],
            fill_mode='nearest'
        ) if augment else None

    def __len__(self):
        return int(np.ceil(len(self.image_files) / self.batch_size))

    def __getitem__(self, idx):
        start_idx = idx * self.batch_size
        end_idx = min((idx + 1) * self.batch_size, len(self.image_files))
        batch_files = self.image_files[start_idx:end_idx]
        batch_labels = self.labels[start_idx:end_idx]

        images = []
        for file in batch_files:
            img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, self.dim)
                img = img / 255.0
                images.append(img)
            else:
                print(f"Warning: Failed to load image {file}")
        
        if not images:
            print(f"Warning: No valid images in batch {idx}")
            return np.zeros((0, self.dim[0], self.dim[1], 1)), np.zeros((0,))
        
        images = np.array(images)
        images = np.expand_dims(images, axis=-1)
        
        if self.augment:
            images = np.array([self.datagen.random_transform(img) for img in images])
        
        return images, np.array(batch_labels)

def load_and_preprocess_data(data_dir, dim=(64, 64)):
    try:
        tumor_files = glob(os.path.join(data_dir, 'yes\\*.jpg')) + glob(os.path.join(data_dir, 'yes\\*.JPG'))
        no_tumor_files = glob(os.path.join(data_dir, 'no\\*.jpg')) + glob(os.path.join(data_dir, 'no\\*.JPG'))
        
        if not tumor_files and not no_tumor_files:
            raise ValueError(f"No images found in {data_dir}. Check dataset path.")
        
        image_files = tumor_files + no_tumor_files
        labels = [1] * len(tumor_files) + [0] * len(no_tumor_files)
        
        if len(image_files) == 0:
            raise ValueError("No valid images loaded. Ensure dataset contains valid JPG images.")
        
        X_train_files, X_val_files, y_train, y_val = train_test_split(image_files, labels, test_size=0.2, random_state=42)
        
        print(f"Training set: {len(X_train_files)} images, {sum(y_train)} tumors, {len(y_train) - sum(y_train)} no tumors")
        print(f"Validation set: {len(X_val_files)} images, {sum(y_val)} tumors, {len(y_val) - sum(y_val)} no tumors")
        
        class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = {0: class_weights[0] * 1.5, 1: class_weights[1]}  # Increased no-tumor weight
        print(f"Adjusted class weights: {class_weight_dict}")
        
        train_generator = DataGenerator(X_train_files, y_train, batch_size=4, dim=dim, augment=True)
        val_generator = DataGenerator(X_val_files, y_val, batch_size=4, dim=dim, augment=False)
        
        print(f"Loaded {len(X_train_files)} training images and {len(X_val_files)} validation images.")
        return train_generator, val_generator, len(X_train_files), len(X_val_files), class_weight_dict, X_val_files, y_val
    except Exception as e:
        print(f"Error in data preprocessing: {e}")
        raise

try:
    train_generator, val_generator, train_size, val_size, class_weight_dict, X_val_files, y_val = load_and_preprocess_data(DATASET_PATH, dim=(64, 64))
    # For GPU systems, uncomment for 128x128:
    # train_generator, val_generator, train_size, val_size, class_weight_dict, X_val_files, y_val = load_and_preprocess_data(DATASET_PATH, dim=(128, 128))
except Exception as e:
    print(f"Failed to create data generators: {e}")
    raise

def build_cnn(input_shape=(64, 64, 1), num_classes=1):
    inputs = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.02))(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.02))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.02))(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.02), name='last_conv')(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.6)(x)
    output = Dense(num_classes, activation='sigmoid', dtype='float32')(x)
    
    model = Model(inputs, output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    
    model.summary()
    return model

os.makedirs('model', exist_ok=True)
model = build_cnn()

lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
early_stopping = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

history = model.fit(train_generator, 
                    epochs=30,
                    steps_per_epoch=train_size // 4,
                    validation_data=val_generator,
                    validation_steps=val_size // 4,
                    class_weight=class_weight_dict,
                    callbacks=[lr_scheduler, early_stopping])
model.save('model\\cnn_brain_tumor_improved.h5')
print("Training complete.")
print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")

# Generate confusion matrix and classification report with adjusted threshold
val_images = []
val_labels = y_val
for file in X_val_files:
    img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = cv2.resize(img, (64, 64))  # Update to (128, 128) if using higher resolution
        img = img / 255.0
        img = np.expand_dims(img, axis=-1)
        val_images.append(img)
val_images = np.array(val_images)
val_predictions = (model.predict(val_images) > 0.6).astype(int).flatten()  # Adjusted threshold

cm = confusion_matrix(val_labels, val_predictions)
print("Confusion Matrix (threshold=0.6):")
print(cm)
print("\nClassification Report (threshold=0.6):")
print(classification_report(val_labels, val_predictions, target_names=['No Tumor', 'Tumor']))

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Tumor', 'Tumor'], yticklabels=['No Tumor', 'Tumor'])
plt.title('Confusion Matrix (threshold=0.6)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

# Test prediction for 5 no.jpg
test_image_path = os.path.join(DATASET_PATH, 'no', '5 no.jpg')
if os.path.exists(test_image_path):
    img = cv2.imread(test_image_path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = cv2.resize(img, (64, 64))
        img = img / 255.0
        img = np.expand_dims(img, axis=(0, -1))
        prediction = model.predict(img)
        result = 'Tumor Detected' if prediction[0][0] > 0.6 else 'No Tumor Detected'
        confidence = float(prediction[0][0]) * 100 if result == 'Tumor Detected' else (1 - float(prediction[0][0])) * 100
        print(f"\nTest Prediction for 5 no.jpg:")
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence:.2f}%")
    else:
        print(f"Failed to load {test_image_path}")
else:
    print(f"{test_image_path} not found")