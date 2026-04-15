import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

DATA_PATH = "train.txt"
MODEL_PATH = "emotion_classifier_joblib.pkl"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset file not found: {DATA_PATH}")

# Load the dataset
# Each line in train.txt is expected to be: text;label
# If the text itself contains semicolons, adjust parsing accordingly.
df = pd.read_csv(DATA_PATH, sep=';', names=['text', 'label'], encoding='utf-8', engine='python')

# Drop empty rows if any
initial_count = len(df)
df = df.dropna(subset=['text', 'label']).reset_index(drop=True)
print(f"Loaded {len(df)} samples (dropped {initial_count - len(df)} empty rows)")

# Encode the emotion labels
label_encoder = LabelEncoder()
df['label_id'] = label_encoder.fit_transform(df['label'])

# Split dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['label_id'],
    test_size=0.2,
    random_state=42,
    stratify=df['label_id']
)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Build a text classification pipeline
pipeline = make_pipeline(
    TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words='english'),
    LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
)

# Train the model
pipeline.fit(X_train, y_train)

# Evaluate on the test set
predictions = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Test accuracy: {accuracy:.4f}")
print("Classification report:")
print(classification_report(y_test, predictions, target_names=label_encoder.classes_))

# Save the trained pipeline and label encoder
joblib.dump({
    'pipeline': pipeline,
    'label_encoder': label_encoder,
}, MODEL_PATH)

print(f"Saved trained model to {MODEL_PATH}")
