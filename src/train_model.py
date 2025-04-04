import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from config_loader import PATHS
import os
import joblib

def decision_tree_training():

    df = pd.read_csv(PATHS["data"]["processed"])


    X = df.drop(columns=["diseases","diseases_encoded"])
    y = df["diseases_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2, random_state=0)

    pred_symptom_model = DecisionTreeClassifier(class_weight="balanced", random_state=1)
    
    pred_symptom_model.fit(X=X_train, y=y_train)
    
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