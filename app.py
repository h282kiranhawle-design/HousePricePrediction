from flask import Flask, request, jsonify
import pickle
import numpy as np

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route("/")
def home():
    return "House Price Prediction API"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    area = data['area']
    bedrooms = data['bedrooms']
    bathrooms = data['bathrooms']
    location_rating = data['location_rating']

    prediction = model.predict([[area, bedrooms, bathrooms, location_rating]])

    return jsonify({
        "Predicted House Price (Lakhs)": round(prediction[0], 2)
    })

if __name__ == "__main__":
    app.run(debug=True)

