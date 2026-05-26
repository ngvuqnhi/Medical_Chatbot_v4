import pickle
import json
from sentence_transformers import SentenceTransformer, util
import numpy as np
import pandas as pd
from config_loader import PATHS

# Lazy loading
_model = None
_symptoms_df = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-mpnet-base-v2')
    return _model

def get_symptoms_df():
    global _symptoms_df
    if _symptoms_df is None:
        _symptoms_df = pd.read_csv(PATHS["data"]["processed"]["symptoms_labels"])
    return _symptoms_df

def load_intent_desc(path_json):
    with open(path_json, 'r', encoding='utf-8') as f:
        intent_desc = json.load(f)
    
    intent_description = []
    intent_labels = []
    
    for intent, descs in intent_desc.items():
        for desc in descs:
            intent_description.append(desc)
            intent_labels.append(intent)
    return intent_description, intent_labels

def save_intent_embedding(path_json, output_pkl):
    intent_description, intent_labels = load_intent_desc(path_json)
    embeddings = get_model().encode(intent_description, convert_to_tensor=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(
            {
                "intent_embeddings": embeddings,
                "intent_description": intent_description,
                "intent_labels": intent_labels
            }, f
        )

def save_disease_embedding(path_json, output_pkl):
    disease = pd.read_csv(path_json)
    disease_list = disease['diseases'].tolist()
    embedding = get_model().encode(disease_list, convert_to_tensor=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(
            {
                "disease_embeddings": embedding,
                "disease_list": disease_list
            }, f
        )

def load_symptoms_desc(path_json):
    """Tải mô tả triệu chứng từ file JSON"""
    with open(path_json, 'r', encoding='utf-8') as f:
        symptom_desc = json.load(f)
        
    descriptions = []
    labels = []
    for label, descs in symptom_desc.items():
        for desc in descs:
            descriptions.append(desc)
            labels.append(label)
    return descriptions, labels

def save_symptoms_embedding(path_json, output_pkl):
    """Lưu embedding mô tả triệu chứng vào file pkl"""
    descriptions, labels = load_symptoms_desc(path_json)
    embeddings = get_model().encode(descriptions, convert_to_tensor=True)
    with open(output_pkl, 'wb') as f:
        pickle.dump(
            {
                "desc_embeddings": embeddings,
                "descriptions": descriptions,
                "labels": labels
            }, f
        )

def convert_symptoms(labels):
    """Chuyển đổi triệu chứng thành vector nhị phân"""
    symptom_list = get_symptoms_df()['symptom'].tolist()
    vector = np.zeros((1, len(symptom_list)))
    valid_labels = []
    invalid_labels = []

    for label in labels:
        if label in symptom_list:
            index = symptom_list.index(label)
            vector[0, index] = 1
            valid_labels.append(label)
        else:
            invalid_labels.append(label)

    if invalid_labels:
        print(f"Warning: {invalid_labels} not found in symptom list.")
    
    vector_df = pd.DataFrame(vector, columns=symptom_list)
    return vector_df

if __name__ == '__main__':
    save_intent_embedding("data/data_dict/intent.json", "models/intent_desc_embeddings.pkl")
    save_disease_embedding("data/processed/disease_labels.csv", "models/disease_embeddings.pkl")
    save_symptoms_embedding("data/data_dict/symptom_desc.json", "models/symptoms_desc_embeddings.pkl")