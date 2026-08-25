import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

# =====================================
# LOAD DATA
# =====================================

df = pd.read_csv("data/cleaned_pneumonia.csv")

print("\n==============================")
print("DATASET INFORMATION")
print("==============================")

print("Dataset Shape:", df.shape)

# =====================================
# PREPROCESSING
# =====================================

df = df.drop(columns=["PatientID"])

df["Gender"] = df["Gender"].map({
    "M": 1,
    "F": 0
})

df["Cough"] = df["Cough"].map({
    "Dry": 0,
    "Wet": 1,
    "Bloody": 2
})

df["Fever"] = df["Fever"].map({
    "Low": 0,
    "Moderate": 1,
    "High": 2
})

df["Shortness_of_breath"] = df["Shortness_of_breath"].map({
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3
})

df["Diagnosis"] = df["Diagnosis"].map({
    "No": 0,
    "Yes": 1
})

# =====================================
# CLASS DISTRIBUTION
# =====================================

print("\n==============================")
print("CLASS DISTRIBUTION")
print("==============================")

print(df["Diagnosis"].value_counts())

# =====================================
# FEATURES
# =====================================

FEATURES = [
    "Gender",
    "Age",
    "Cough",
    "Fever",
    "Shortness_of_breath",
    "Oxygen_saturation"
]

X = df[FEATURES]
y = df["Diagnosis"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# MODEL
# =====================================

model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =====================================
# METRICS
# =====================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred
).ravel()

specificity = tn / (tn + fp)

# =====================================
# RESULTS
# =====================================

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Accuracy      : {accuracy:.4f}")
print(f"Precision     : {precision:.4f}")
print(f"Recall        : {recall:.4f}")
print(f"Specificity   : {specificity:.4f}")
print(f"F1 Score      : {f1:.4f}")
print(f"ROC-AUC       : {auc:.4f}")

# =====================================
# CONFUSION MATRIX
# =====================================

print("\n==============================")
print("CONFUSION MATRIX")
print("==============================")

print(confusion_matrix(y_test, y_pred))

# =====================================
# CLASSIFICATION REPORT
# =====================================

print("\n==============================")
print("CLASSIFICATION REPORT")
print("==============================")

print(classification_report(y_test, y_pred))

# =====================================
# FEATURE IMPORTANCE
# =====================================

print("\n==============================")
print("FEATURE IMPORTANCE")
print("==============================")

importance = model.feature_importances_

for feature, score in zip(FEATURES, importance):
    print(f"{feature:<25} : {score:.4f}")

# =====================================
# CROSS VALIDATION
# =====================================

print("\n==============================")
print("5-FOLD CROSS VALIDATION")
print("==============================")

cv_scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("Fold Scores:")
print(cv_scores)

print(f"\nMean CV Accuracy: {cv_scores.mean():.4f}")

# =====================================
# SAVE MODEL
# =====================================

joblib.dump(
    model,
    "pneumonia_model.pkl"
)

print("\n==============================")
print("MODEL SAVED SUCCESSFULLY")
print("==============================")