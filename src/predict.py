from sentence_transformers import SentenceTransformer, util
import pickle
import joblib
from config_loader import PATHS
import numpy as np
import string
from collections import defaultdict
import torch
import pandas as pd
from heapq import heappush, heappop


# Lazy loading
_model = None
_rf_model = None
_disease_encoded = None
_symptoms_desc_embeddings = None
_intent_desc_embeddings = None
_disease_embeddings_file = None
_disease_symptom_data = None
_disease_symptom_map = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer('all-mpnet-base-v2')
    return _model

def get_rf_model():
    global _rf_model
    if _rf_model is None:
        _rf_model = joblib.load(PATHS["models"]["random_forest"])
    return _rf_model

def get_disease_encoded():
    global _disease_encoded
    if _disease_encoded is None:
        _disease_encoded = joblib.load(PATHS["data"]["processed"]["label_encoder"])
    return _disease_encoded

def get_symptoms_desc_embeddings():
    global _symptoms_desc_embeddings
    if _symptoms_desc_embeddings is None:
        with open(PATHS["models"]["symptoms_desc_embeddings"], 'rb') as f:
            _symptoms_desc_embeddings = pickle.load(f)
    return _symptoms_desc_embeddings

def get_intent_desc_embeddings():
    global _intent_desc_embeddings
    if _intent_desc_embeddings is None:
        with open(PATHS["models"]["intent_desc_embeddings"], 'rb') as f:
            _intent_desc_embeddings = pickle.load(f)
    return _intent_desc_embeddings

def get_disease_embeddings():
    global _disease_embeddings_file
    if _disease_embeddings_file is None:
        with open(PATHS["models"]["disease_embeddings"], 'rb') as f:
            _disease_embeddings_file = pickle.load(f)
    return _disease_embeddings_file

def get_disease_symptom_data():
    global _disease_symptom_data
    if _disease_symptom_data is None:
        _disease_symptom_data = pd.read_csv(PATHS["data"]["processed"]["encoded_data"])
    return _disease_symptom_data

def get_disease_symptom_map():
    global _disease_symptom_map
    if _disease_symptom_map is None:
        data = get_disease_symptom_data()
        symptom_cols = [col for col in data.columns if col not in ['diseases', 'diseases_encoded']]
        _disease_symptom_map = {}
        for disease in data['diseases'].unique():
            disease_data = data[data['diseases'] == disease][symptom_cols]
            _disease_symptom_map[disease] = [frozenset(row[row == 1].index) for _, row in disease_data.iterrows()]
    return _disease_symptom_map

# Embedding cache
_embedding_cache = {}

session_symptoms = defaultdict(list)
MAX_SYMPTOMS = 50  

def preprocess_input(user_input):
    user_input = user_input.lower()
    user_input = user_input.translate(str.maketrans('', '', string.punctuation))
    return user_input

def get_embedding(user_input):
    if user_input not in _embedding_cache:
        _embedding_cache[user_input] = get_model().encode(user_input, convert_to_tensor=True)
    return _embedding_cache[user_input]

def classify_intent(user_input):
    """Phân loại ý định của người dùng | Return intent_label (str)"""
    user_input = preprocess_input(user_input)
    user_embedding = get_embedding(user_input)
    
    intent_desc = get_intent_desc_embeddings()
    similarities = util.cos_sim(user_embedding, intent_desc['intent_embeddings'])[0]
    
    idx_intent = torch.argmax(similarities)
    return intent_desc['intent_labels'][idx_intent]

def calculate_dynamic_threshold(similarities, percentile=90):
    """Tính ngưỡng dựa trên phân vị của các giá trị tương đồng"""
    return np.percentile(similarities.cpu().numpy(), percentile)

def predict_symptom(user_input, default_threshold=0.85, intent="unknown"):
    user_input = preprocess_input(user_input)
    user_embedding = get_embedding(user_input)
    
    symptoms_desc = get_symptoms_desc_embeddings()
    similarities = util.cos_sim(user_embedding, symptoms_desc['desc_embeddings'])[0]
    
    dynamic_threshold = calculate_dynamic_threshold(similarities, percentile=95)
    
    word_count = len(user_input.split())
    context_adjustment = 0.1 if word_count > 3 else 0.0
    intent_adjustment = 0.05 if intent == "predict_disease" else 0.0
    
    threshold = min(default_threshold, dynamic_threshold) - context_adjustment - intent_adjustment
    threshold = max(threshold, 0.6) 
    
    predicted_labels = []
    for idx, similarity in enumerate(similarities):
        if similarity >= threshold:
            predicted_labels.append(symptoms_desc['labels'][idx])
    
    predicted_labels = list(set(predicted_labels))
    if not predicted_labels:
        return ["Please describe symptoms clearly, e.g., fever, cough, headache."]
    return predicted_labels

def get_disease_entity(user_input, default_threshold=0.6, intent="unknown"):
    """Trích xuất bệnh với ngưỡng động"""
    user_input = preprocess_input(user_input)
    user_embedding = get_embedding(user_input)
    
    disease_data = get_disease_embeddings()
    similarities = util.cos_sim(user_embedding, disease_data['disease_embeddings'])[0]
    

    dynamic_threshold = calculate_dynamic_threshold(similarities, percentile=85)  
    
    # Điều chỉnh dựa trên ngữ cảnh
    word_count = len(user_input.split())
    context_adjustment = 0.05 if word_count > 3 else 0.0 

    
    threshold = min(default_threshold, dynamic_threshold) - context_adjustment
    threshold = max(threshold, 0.4)
    
    idx_disease = torch.argmax(similarities)
    if similarities[idx_disease] >= threshold:
        return disease_data['disease_list'][idx_disease]
    return None

def update_session_symptoms(session_id, user_input, intent="unknown", default_threshold=0.8):
    """Cập nhật triệu chứng vào phiên chat với ngưỡng động"""
    new_symptoms = predict_symptom(user_input, default_threshold, intent)
    if isinstance(new_symptoms, list) and new_symptoms and new_symptoms[0].startswith("Please"):
        return []
    
    current_symptoms = session_symptoms[session_id]
    for symptom in new_symptoms:
        if symptom not in current_symptoms:
            current_symptoms.append(symptom)
    
    if len(current_symptoms) > MAX_SYMPTOMS:
        current_symptoms = current_symptoms[-MAX_SYMPTOMS:]
    
    session_symptoms[session_id] = current_symptoms
    return current_symptoms

def clear_session(session_id):
    """Xóa triệu chứng của phiên chat"""
    if session_id in session_symptoms:
        del session_symptoms[session_id]
    return {"message": "Session cleared"}

def predict_disease(vector_df):
    """Dự đoán bệnh | Return diseases (list), probs (list), all_diseases (list), all_probs (list)"""
    diseases = []
    probs = []
    all_diseases = []
    all_probs = []
    pred_proba = get_rf_model().predict_proba(vector_df)

    top_n = 5
    top_n_indices = np.argsort(pred_proba[0])[::-1][:top_n]

    # Lấy top 5 bệnh và xác suất
    for index in top_n_indices:
        disease_name = get_disease_encoded().inverse_transform([index])[0]
        prob = round(pred_proba[0][index] * 100, 2)
        if prob > 30:
            diseases.append(disease_name)
            probs.append(prob)
        all_diseases.append(disease_name)
        all_probs.append(prob)

    return diseases, probs, all_diseases, all_probs

def suggest_next_symptom(current_symptoms, target_disease, max_questions=5):
    symptom_cols = [col for col in get_disease_symptom_data().columns if col not in ['diseases', 'diseases_encoded']]
    disease_symptom_map = get_disease_symptom_map()

    if target_disease not in disease_symptom_map:
        # Dự phòng: Chọn triệu chứng phổ biến nếu target_disease không hợp lệ
        common_symptoms = ['fever', 'cough', 'headache'] 
        for symptom in common_symptoms:
            if symptom not in current_symptoms and symptom in symptom_cols:
                return symptom
        return None

    target_symptoms = set()
    for comb in disease_symptom_map[target_disease]:
        target_symptoms.update(comb)
    symptom_cols = [s for s in symptom_cols if s in target_symptoms and s not in current_symptoms]

    if not symptom_cols:
        return None

    def get_possible_diseases(symptoms, disease_map):
        symptoms_set = set(symptoms)
        possible_diseases = []
        for disease, symptom_combinations in disease_map.items():
            for comb in symptom_combinations:
                if symptoms_set.issubset(comb) and all(s not in comb for s in symptom_cols if s not in symptoms_set):
                    possible_diseases.append(disease)
                    break
        return list(set(possible_diseases))

    def heuristic(possible_diseases):
        if len(possible_diseases) <= 1 or target_disease in possible_diseases:
            return 0
        return len(possible_diseases)

    open_set = []
    start_state = (frozenset(current_symptoms), 0)
    heappush(open_set, (0, 0, start_state))
    closed_set = set()

    while open_set:
        _, g_score, (symptoms, _) = heappop(open_set)
        symptoms = set(symptoms)

        if (frozenset(symptoms), g_score) in closed_set:
            continue

        closed_set.add((frozenset(symptoms), g_score))
        possible_diseases = get_possible_diseases(symptoms, disease_symptom_map)

        if target_disease in possible_diseases and len(possible_diseases) <= 1 or g_score >= max_questions:
            if symptoms != set(current_symptoms):
                next_symptom = list(symptoms - set(current_symptoms))[0]
                return next_symptom
            return None

        for symptom in symptom_cols:
            if symptom not in symptoms:
                new_symptoms = symptoms | {symptom}
                new_possible_diseases = get_possible_diseases(new_symptoms, disease_symptom_map)
                new_g_score = g_score + 1
                h_score = heuristic(new_possible_diseases)
                f_score = new_g_score + h_score

                if (frozenset(new_symptoms), new_g_score) not in closed_set:
                    heappush(open_set, (f_score, new_g_score, (frozenset(new_symptoms), new_g_score)))

    # Dự phòng: Chọn triệu chứng đầu tiên từ symptom_cols nếu A* thất bại
    return symptom_cols[0] if symptom_cols else None