import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# 1. Load the split labels
train_df = pd.read_csv(os.path.join('reports', 'train_labels.csv'))
val_df = pd.read_csv(os.path.join('reports', 'val_labels.csv'))
test_df = pd.read_csv(os.path.join('reports', 'test_labels.csv'))

# Define target image size based on your transfer learning model 
# (e.g., 224x224 for ResNet/MobileNet, 299x299 for Inception)
IMG_SIZE = (224, 224) 
BATCH_SIZE = 32

# 2. Set up the Training Data Generator WITH Heavy Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,              # Normalize pixel values to [0,1]
    rotation_range=40,           # Randomly rotate images
    width_shift_range=0.2,       # Randomly translate images horizontally
    height_shift_range=0.2,      # Randomly translate images vertically
    shear_range=0.2,             # Randomly apply shearing
    zoom_range=0.2,              # Randomly zoom inside pictures
    horizontal_flip=True,        # Randomly flip half the images horizontally
    vertical_flip=True,          # Vertical flips are also valid for skin lesions
    fill_mode='nearest'          # Strategy for filling in newly created pixels
)

# 3. Set up the Validation/Testing Generator WITHOUT Augmentation
# We ONLY normalize the pixel values here. Never augment validation or test data!
val_test_datagen = ImageDataGenerator(rescale=1./255)

# 4. Create the iterators
print("Setting up Training Generator:")
train_generator = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col='image_path',          # Column containing the absolute image paths
    y_col='diagnosis',           # Column containing the class labels
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',    # Because we have 8 classes (multi-class classification)
    shuffle=True                 # Shuffle training data
)

print("\nSetting up Validation Generator:")
val_generator = val_test_datagen.flow_from_dataframe(
    dataframe=val_df,
    x_col='image_path',
    y_col='diagnosis',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False                # Do not shuffle validation data
)

print("\nSetting up Testing Generator:")
test_generator = val_test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='image_path',
    y_col='diagnosis',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False                # Do not shuffle testing data
)


import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# 5. Compute Class Weights (To handle your imbalanced NV vs DF/VASC classes)
print("\nCalculating class weights...")
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights = dict(enumerate(class_weights_array))

# 6. Load Pre-trained Base Model (MobileNetV2)
print("Loading base model...")
base_model = MobileNetV2(
    weights='imagenet', 
    include_top=False, 
    input_shape=IMG_SIZE + (3,) 
)

# Freeze the base model for Phase 1
base_model.trainable = False

# 7. Add Custom Classification Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x) 
predictions = Dense(8, activation='softmax')(x) 

model = Model(inputs=base_model.input, outputs=predictions)

# 8. Compile the Model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 9. Set up Callbacks to save the model
if not os.path.exists('models'):
    os.makedirs('models')

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss'),
    ModelCheckpoint('models/best_skin_model.keras', save_best_only=True, monitor='val_loss')
]

# 10. Start Training
print("\nStarting Training Phase 1...")
history = model.fit(
    train_generator,
    epochs=15, 
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=callbacks
)
print("\nPhase 1 Training Complete! Best model saved to 'models/best_skin_model.keras'.")