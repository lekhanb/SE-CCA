import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score

# 1. Load Test Data (NO rescale=1./255 for EfficientNet)
test_df = pd.read_csv(os.path.join('reports', 'test_labels.csv'))
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

test_datagen = ImageDataGenerator()
test_generator = test_datagen.flow_from_dataframe(
    dataframe=test_df,
    x_col='image_path',
    y_col='diagnosis',
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# 2. Load EfficientNetB0 Model & Predict
print("Loading fine-tuned EfficientNetB0 model...")
model = load_model('models/best_efficientnet_model.keras')

print("Generating predictions on test set...")
predictions = model.predict(test_generator, verbose=1)
y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# 3. Print Detailed Metrics
overall_acc = np.mean(y_pred == y_true)
balanced_acc = balanced_accuracy_score(y_true, y_pred)

print(f"\nOverall Test Accuracy:  {overall_acc * 100:.2f}%")
print(f"Balanced Test Accuracy: {balanced_acc * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# 4. Save Confusion Matrix Image
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
plt.title('EfficientNetB0 Fine-Tuned Confusion Matrix')
plt.ylabel('Actual Diagnosis')
plt.xlabel('Predicted Diagnosis')
plt.tight_layout()
plt.savefig(os.path.join('reports', 'efficientnet_confusion_matrix.png'))
print("Confusion matrix saved to 'reports/efficientnet_confusion_matrix.png'.")