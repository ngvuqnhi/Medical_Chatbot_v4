import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from config_loader import PATHS
import os
import joblib
from imblearn.over_sampling import SMOTE

def decision_tree_training():

    df = pd.read_csv(PATHS["data"]["processed"]["encoded_data"])


    X = df.drop(columns=["diseases","diseases_encoded"])
    y = df["diseases_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Áp dụng SMOTE
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    pred_symptom_model = DecisionTreeClassifier(random_state=42)
    pred_symptom_model.fit(X_resampled, y_resampled)  # Huấn luyện mô hình với dữ liệu SMOTE

    y_pred = pred_symptom_model.predict(X_test)

    print("\nKiem tra")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    
    print("Phan phoi du lieu:")
    print(pd.Series(y_train).value_counts())
    
    model_path = PATHS['models']['decision_tree']
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pred_symptom_model, model_path)


if __name__ == "__main__":
    decision_tree_training()