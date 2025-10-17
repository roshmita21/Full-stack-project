# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import pickle
# from sklearn.preprocessing import MultiLabelBinarizer

# app = Flask(__name__)
# CORS(app)

# # Load model
# with open('model.pkl', 'rb') as f:
#     model = pickle.load(f)

# symptom_list = ['headache', 'fever', 'cough', 'sore throat', 'fatigue']  # Update this
# mlb = MultiLabelBinarizer(classes=symptom_list)
# mlb.fit([symptom_list])

# @app.route('/predict', methods=['POST'])
# def predict():
#     data = request.get_json()
#     symptoms = data.get('symptoms', [])

#     if not symptoms:
#         return jsonify({'error': 'No symptoms provided'}), 400

#     input_data = mlb.transform([symptoms])
#     prediction = model.predict(input_data)[0]

#     return jsonify({'prediction': prediction})

# if __name__ == '__main__':
#     app.run(port=5001, debug=True)


# app.py (Flask version of your Streamlit code)

# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import joblib
# import pandas as pd
# import numpy as np

# app = Flask(__name__)
# CORS(app)

# # Load model, label encoder, and symptoms list
# model = joblib.load('logistic_model.pkl')
# le = joblib.load('label_encoder.pkl')
# all_symptoms = joblib.load('symptom_list.pkl')

# @app.route('/predict', methods=['POST'])
# def predict():
#     data = request.get_json()
#     selected_symptoms = data.get('symptoms', [])

#     if not selected_symptoms:
#         return jsonify({'error': 'No symptoms provided'}), 400

#     # Create one-hot input
#     input_data = pd.DataFrame(np.zeros((1, len(all_symptoms))), columns=all_symptoms)
#     for symptom in selected_symptoms:
#         if symptom in input_data.columns:
#             input_data.at[0, symptom] = 1

#     # Predict
#     prediction = model.predict(input_data)[0]
#     disease = le.inverse_transform([prediction])[0]

#     return jsonify({'prediction': disease})

# if __name__ == '__main__':
#     app.run(debug=True, port=5000)


from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model, label encoder, and symptoms list
model = joblib.load('logistic_model.pkl')
le = joblib.load('label_encoder.pkl')
all_symptoms = joblib.load('symptom_list.pkl')

# Route to send symptoms list to React
@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify(all_symptoms)

# Route to predict disease
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    selected_symptoms = data.get('symptoms', [])

    if not selected_symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    # Create one-hot encoded input
    input_data = pd.DataFrame(np.zeros((1, len(all_symptoms))), columns=all_symptoms)
    for symptom in selected_symptoms:
        if symptom in input_data.columns:
            input_data.at[0, symptom] = 1

    # Make prediction
    prediction = model.predict(input_data)[0]
    disease = le.inverse_transform([prediction])[0]

    return jsonify({'prediction': disease})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
