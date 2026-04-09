import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=10000))
    ]),
    
    "Random Forest": Pipeline([
        ("rf", RandomForestClassifier(n_estimators=150, random_state=42))
    ]),
    
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(probability=True))
    ])
}

results = {}

# Train & Evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"{name}: {acc:.4f}")

# Save best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

pickle.dump(best_model, open("model.pkl", "wb"))

# Save results
pickle.dump(results, open("results.pkl", "wb"))

print(f"✅ Best Model: {best_model_name}")