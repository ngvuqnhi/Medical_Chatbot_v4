import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, classification_report
from config_loader import PATHS
from imblearn.over_sampling import SMOTE
import os
import joblib

def random_forest_training():
    data = pd.read_csv(PATHS['data']['processed']['encoded_data'])
    
    X = data.drop(columns=["diseases","diseases_encoded"])
    y = data["diseases_encoded"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    smote = SMOTE(random_state=42)
    X_resembled, y_resembled = smote.fit_resample(X_train, y_train)
    
    model = RandomForestClassifier(random_state=42)
    model.fit(X=X_resembled, y=y_resembled)
    
    y_predict = model.predict(X_test)
    
    print("Danh gia mo hinh: ")
    print(f"Accuracy: {accuracy_score(y_test, y_predict)}")
    print(f"Classification report: {classification_report(y_test, y_predict)}")
    
    model_path = PATHS["models"]["random_forest"]
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    
if __name__ == '__main__':
    random_forest_training()