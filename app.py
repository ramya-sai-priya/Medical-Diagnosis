
from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

diabetes_model = joblib.load(os.path.join(BASE_DIR, "diabetes_model.pkl"))
heart_model = joblib.load(os.path.join(BASE_DIR, "heart_model.pkl"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/diabetes', methods=['GET', 'POST'])
def diabetes():
    if request.method == 'POST':
        features = [float(x) for x in request.form.values()]
        prediction = diabetes_model.predict([features])
        result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"
        return render_template("result.html", prediction=result)
    return render_template("diabetes.html")

@app.route('/heart', methods=['GET', 'POST'])
def heart():
    if request.method == 'POST':
        features = [float(x) for x in request.form.values()]
        prediction = heart_model.predict([features])
        result = "Heart Disease Detected" if prediction[0] == 1 else "No Heart Disease"
        return render_template("result.html", prediction=result)
    return render_template("heart.html")

if __name__ == "__main__":
    app.run(debug=True)
