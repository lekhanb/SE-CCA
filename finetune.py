import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
import os

# 1. Rebuild the Data Pipelines
print("Setting up data generators...")
train_df = pd.read_csv(os.path.join('reports', 'train_labels.csv'))
val_df = pd.read_csv(os.path.join('reports', 'val_labels.csv'))
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255, rotation_range=40, width_shift_range=0.2,
    height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
    horizontal_flip=True, vertical_flip=True, fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df, x_col='image_path', y_col='diagnosis',
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True
)
val_generator = val_datagen.flow_from_dataframe(
    dataframe=val_df, x_col='image_path', y_col='diagnosis',
    target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# 2. Recalculate Class Weights
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights_array))

# 3. Load the Phase 1 Model
print("\nLoading Phase 1 model...")
model = load_model('models/best_skin_model.keras')

# 4. Unfreeze the Entire Network
print("Unfreezing all layers for fine-tuning...")
for layer in model.layers:
    layer.trainable = True

# 5. Recompile with a VERY LOW Learning Rate (Crucial step)
# We use 1e-5 (0.00001), which is 100x smaller than Phase 1
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Set up Callbacks
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
    ModelCheckpoint('models/finetuned_skin_model.keras', save_best_only=True, monitor='val_loss')
]

# 7. Start Phase 2 Training
print("\nStarting Phase 2: Fine-Tuning...")
history_finetune = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks
)
print("\nPhase 2 Complete! Final model saved to 'models/finetuned_skin_model.keras'.")