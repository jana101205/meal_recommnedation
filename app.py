from flask import Flask, render_template, request, url_for
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load trained model and mapping
model = pickle.load(open('diet_model.pkl', 'rb'))

with open('diet_mapping.pkl', 'rb') as f:
    diet_mapping = pickle.load(f)

# BMI Category Function
def bmi_category(bmi):
    if bmi < 18.5:
        return 0  # Underweight
    elif 18.5 <= bmi <= 24.9:
        return 1  # Normal
    elif 25 <= bmi <= 29.9:
        return 2  # Overweight
    else:
        return 3  # Obese

# Updated Mapping based on selected symptoms
def infer_condition(symptoms):
    symptoms = set(symptoms)

    # If 'none' is selected, treat as Balanced
    if 'none' in symptoms:
        return 'balanced'

    if symptoms & {'fatigue', 'pale_skin', 'short_breath'}:
        return 'iron deficiency'
    if symptoms & {'irregular_periods', 'hair_acne', 'pcos_weight'}:
        return 'pcos'
    if symptoms & {'frequent_urine', 'thirst_hunger', 'blurred_vision'}:
        return 'diabetes'
    if symptoms & {'cold_feeling', 'depression'}:
        return 'thyroid'

    return 'balanced'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/quiz')
def quiz():
    return render_template('quiz.html')

@app.route('/result', methods=['POST'])
def result():
    # Get form data
    age = int(request.form['age'])
    weight = float(request.form['weight'])
    height = float(request.form['height']) / 100  # Convert cm to meters
    symptom_data = {}
    symptom_data['Age'] = age
    symptom_data['Weight'] = weight
    symptom_data['Height'] = height
    bmi = weight / (height ** 2)
    symptom_data["BMI"] = bmi  # Only if your model uses this
    symptom_data['BMI_Category'] = bmi_category(bmi)
    # Match exact feature names from training CSV
    symptom_features = [
        "Fatigue", "Pale Skin", "Dizziness", "Frequent Urination", "Excessive Thirst",
        "Unexplained Weight Loss", "Irregular Periods", "Excess Hair Growth",
        "Acne", "Weight Gain", "Cold Sensitivity"
    ]

    # Initialize 0s
    for symptom in symptom_features:
        symptom_data[symptom] = 0
    # Get selected symptoms from form (checkboxes)
    selected = request.form.getlist('symptoms')
    for s in selected:
        if s in symptom_data:
            symptom_data[s] = 1

    # Encode condition
    condition = infer_condition(selected).lower()
    condition_map = {'thyroid': 0, 'pcos': 1, 'diabetes': 2, 'Iron Deficiency': 3, 'balanced': 4}
    condition_code = condition_map.get(condition, 4)
    print("Symptom Data ",symptom_data)
    # Update the input DataFrame with symptom data and the calculated BMI
    input_df = pd.DataFrame([symptom_data])
    print("DF : ", input_df)
    # Predict using model
    pred_code = model.predict(input_df)[0]

    # Get diet name from prediction
    predicted_diet = diet_mapping.get(pred_code, "unknown").lower().replace(" ", "_")
    txt_path = os.path.join("static", "meal_plan", f"{predicted_diet}.txt")

    # Debugging
    print("DEBUG: Age:", age)
    print("DEBUG: BMI Category:", bmi)
    print("DEBUG: Inferred Condition:", condition)
    print("DEBUG: Prediction Code:", pred_code)
    print("DEBUG: Mapped Diet:", predicted_diet)
    print("DEBUG: File path:", txt_path)

    try:
        with open(txt_path, "r", encoding='utf-8') as file:
            diet_text = file.read()
    except FileNotFoundError:
        diet_text = "❗ No meal plan found for this condition."

    return render_template('result.html',
                           diet_type=predicted_diet.replace("_", " ").title(),
                           diet_plan=diet_text)

if __name__ == '__main__':
    app.run(debug=True)
