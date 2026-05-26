# app.py
from flask import Flask, render_template, request, jsonify
from config_loader import PATHS
import os
from main import get_res
from predict import clear_session

templates_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', PATHS["gui"]["templates"]))
static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', PATHS['gui']['static']))
app = Flask(__name__, template_folder=templates_dir, static_folder=static_dir)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def ask():
    data = request.get_json()
    user_input = data.get("message", "")
    session_id = data.get("session_id", "")
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    response = get_res(user_input, session_id, symptom_threshold=0.8, disease_threshold=0.6)
    return jsonify({"reply": response})

@app.route("/clear_session", methods=["POST"])
def clear():
    data = request.get_json()
    session_id = data.get("session_id", "")
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    response = clear_session(session_id)
    return jsonify(response)

if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)