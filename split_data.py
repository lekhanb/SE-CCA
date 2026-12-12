import pandas as pd
from sklearn.model_selection import train_test_split
import os

# 1. Load the cleaned labels
data_path = os.path.join('reports', 'cleaned_dataset_labels.csv')
df = pd.read_csv(data_path)

# 2. First split: Separate out the Test set (15%)
# stratify=df['diagnosis'] ensures the class imbalance is maintained
train_val_df, test_df = train_test_split(
    df, 
    test_size=0.15, 
    random_state=42, 
    stratify=df['diagnosis']
)

# 3. Second split: Separate the remaining 85% into Train (70% overall) and Validation (15% overall)
# 15 / 85 is approximately 0.1764 for the validation proportion of the remaining data
train_df, val_df = train_test_split(
    train_val_df, 
    test_size=0.1764, 
    random_state=42, 
    stratify=train_val_df['diagnosis']
)

# 4. Save the splits to your reports folder
train_df.to_csv(os.path.join('reports', 'train_labels.csv'), index=False)
val_df.to_csv(os.path.join('reports', 'val_labels.csv'), index=False)
test_df.to_csv(os.path.join('reports', 'test_labels.csv'), index=False)

print(f"Total images: {len(df)}")
print(f"Training set: {len(train_df)} images")
print(f"Validation set: {len(val_df)} images")
print(f"Testing set: {len(test_df)} images")