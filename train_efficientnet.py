import os
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# 1. Load Split Data
train_df = pd.read_csv(os.path.join('reports', 'train_labels.csv'))
val_df = pd.read_csv(os.path.join('reports', 'val_labels.csv'))

# Gentle oversampling of ultra-rare classes (< 1,200 images) so augmentation creates varied examples
target_min_samples = 1200
balanced_dfs = []
for diagnosis, group in train_df.groupby('diagnosis'):
    if len(group) < target_min_samples:
        oversampled = group.sample(n=target_min_samples, replace=True, random_state=42)
        balanced_dfs.append(oversampled)
    else:
        balanced_dfs.append(group)
train_df_balanced = pd.concat(balanced_dfs).sample(frac=1, random_state=42).reset_index(drop=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# 2. Data Generators (NO rescale=1./255 for EfficientNet!)
train_datagen = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator()

print("Setting up EfficientNetB0 Generators:")
train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df_balanced,
    x_col='image_path',
    y_col='diagnosis',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)
val_generator = val_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='image_path',
    y_col='diagnosis',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# 3. Smoothed Class Weights (Prevents extreme false positives on NV)
raw_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(np.sqrt(raw_weights)))

# 4. Build EfficientNetB0 Model
print("\nLoading EfficientNetB0 base model...")
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=IMG_SIZE + (3,)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
predictions = Dense(8, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# 5. Phase 1: Feature Extraction
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

os.makedirs('models', exist_ok=True)
callbacks_p1 = [
    EarlyStopping(patience=4, restore_best_weights=True, monitor='val_loss'),
    ModelCheckpoint('models/effnet_phase1.keras', save_best_only=True, monitor='val_loss')
]

print("\nStarting EfficientNetB0 Phase 1 (Feature Extraction)...")
model.fit(
    train_generator,
    epochs=12,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks_p1
)

# 6. Phase 2: Partial Fine-Tuning (Top 40 Layers Only)
print("\nUnfreezing top 40 layers of EfficientNetB0 for Phase 2...")
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_p2 = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
    ModelCheckpoint('models/best_efficientnet_model.keras', save_best_only=True, monitor='val_loss')
]

print("\nStarting EfficientNetB0 Phase 2 (Partial Fine-Tuning)...")
model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks_p2
)
print("\nAll Done! Best EfficientNetB0 model saved to 'models/best_efficientnet_model.keras'.")