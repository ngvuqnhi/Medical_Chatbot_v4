# main.py
import logging
from difflib import get_close_matches
from config_loader import PATHS
import predict
import utils
import random
import json
import pandas as pd
import os

logging.basicConfig(
    level=logging.INFO,
    filename='chatbot.log',
    filemode='a',
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

responses_path = PATHS['dict']['response']
with open(responses_path, 'r') as f:
    responses = json.load(f)

info_path = PATHS['dict']['info']
with open(info_path, 'r') as f:
    info = json.load(f)

abs_path = os.path.abspath(PATHS["data"]["processed"]["disease_labels"])
diseases_df = pd.read_csv(abs_path)
disease_list = diseases_df['diseases'].tolist()

def get_res(user_input, session_id, symptom_threshold=0.8, disease_threshold=0.6):
    """
    Lấy phản hồi từ Chatbot với ngưỡng động
    """
    intent = predict.classify_intent(user_input)
    logger.info(f"Input: {user_input}, Intent: {intent}")

    if intent in ["greeting", "thank_you", "sorry", "goodbye", "get_chatbot_information"]:
        return [random.choice(responses[intent])]

    elif intent in ["ask_disease_info", "ask_disease_causes", "ask_treatment"]:
        user_input = predict.preprocess_input(user_input)
        disease_entity = predict.get_disease_entity(user_input, disease_threshold, intent)
        if disease_entity and disease_entity in info:
            logger.info(f"Disease: {disease_entity}, Threshold: {disease_threshold}")
            if intent == "ask_disease_info":
                return [info[disease_entity]['description']]
            elif intent == "ask_disease_causes":
                return [info[disease_entity]['causes']]
            else:
                return [info[disease_entity]['treatment']]
        else:
            suggestions = get_close_matches(disease_entity or user_input, info.keys(), n=3, cutoff=0.6)
            return [f"Did you mean {', '.join(suggestions)}?"] if suggestions else ["I couldn't find that disease."]

    elif intent == "predict_disease":
        all_symptoms = predict.update_session_symptoms(session_id, user_input, intent, symptom_threshold)
        logger.info(f"Symptoms: {all_symptoms}, Threshold: {symptom_threshold}")
        if not all_symptoms:
            return ["I couldn't understand any symptom. For example, do you have fever, cough, or headache?"]

        convert_symptom = utils.convert_symptoms(all_symptoms)
        diseases, probs, all_diseases, all_probs = predict.predict_disease(convert_symptom)
        
        if diseases:
            if all_probs and max(all_probs) < 25:
                target_disease = all_diseases[all_probs.index(max(all_probs))]
                next_symptom = predict.suggest_next_symptom(all_symptoms, target_disease)
                if next_symptom:
                    return [f"To confirm {target_disease}, do you have {next_symptom}?"]
            logger.info(f"Predicted diseases: {diseases}")
            response = [random.choice(responses['guess'])] + \
                       [f"{disease} ({prob}%)" for disease, prob in zip(diseases[:2], probs[:2])] + [". "] + \
                       [random.choice(responses['advice'])] + \
                       [random.choice(responses['question'])]
            return response
        else:
            symptom_list = utils.get_symptoms_df()['symptom'].tolist()
            next_symptom = predict.suggest_next_symptom(all_symptoms, None)
            if next_symptom:
                return[f"To narrow down the diagnosis, do you have {next_symptom}?"]
            return ["I'm analyzing your symptoms. Could you tell me more?"]

    else:
        logger.warning(f"Invalid intent: {intent}")
        return ["I didn't understand that. Could you please rephrase?"]