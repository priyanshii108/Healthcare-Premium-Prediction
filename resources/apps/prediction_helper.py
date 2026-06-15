import pandas as pd
from joblib import load

# Load Models
model_young = load("artifacts\\model_young.joblib")
model_rest = load("artifacts\\model_rest.joblib")

# Load Scalers
scaler_young = load("artifacts\\scaler_young.joblib")
scaler_rest = load("artifacts\\scaler_rest.joblib")


def calculate_normalized_risk(medical_history):

    risk_scores = {
        "diabetes": 6,
        "heart disease": 8,
        "high blood pressure": 6,
        "thyroid": 5,
        "no disease": 0,
        "none": 0
    }

    diseases = medical_history.lower().split(" & ")

    total_risk_score = sum(
        risk_scores.get(disease.strip(), 0)
        for disease in diseases
    )

    return total_risk_score / 14


def preprocess_input(user_input):

    expected_columns = [
        'unnamed: 0',
        'age',
        'number_of_dependants',
        'income_lakhs',
        'insurance_plan',
        'genetical_risk',
        'normalized_risk_score',
        'gender_Male',
        'region_Northwest',
        'region_Southeast',
        'region_Southwest',
        'marital_status_Unmarried',
        'bmi_category_Obesity',
        'bmi_category_Overweight',
        'bmi_category_Underweight',
        'employment_status_Salaried',
        'employment_status_Self-Employed'
    ]

    insurance_plan_encoding = {
        'Bronze': 1,
        'Silver': 2,
        'Gold': 3
    }

    df = pd.DataFrame(0, columns=expected_columns, index=[0])

    # Required because model expects this column
    df['unnamed: 0'] = 0

    # Numerical Features
    df['age'] = user_input['Age']
    df['number_of_dependants'] = user_input['Number of Dependants']
    df['income_lakhs'] = user_input['Income in Lakhs']
    df['genetical_risk'] = user_input['Genetical Risk']

    # Insurance Plan
    df['insurance_plan'] = insurance_plan_encoding[
        user_input['Insurance Plan']
    ]

    # Medical History Risk
    df['normalized_risk_score'] = calculate_normalized_risk(
        user_input['Medical History']
    )

    # Gender
    if user_input['Gender'] == 'Male':
        df['gender_Male'] = 1

    # Region
    if user_input['Region'] == 'Northwest':
        df['region_Northwest'] = 1
    elif user_input['Region'] == 'Southeast':
        df['region_Southeast'] = 1
    elif user_input['Region'] == 'Southwest':
        df['region_Southwest'] = 1

    # Marital Status
    if user_input['Marital Status'] == 'Unmarried':
        df['marital_status_Unmarried'] = 1

    # BMI
    if user_input['BMI Category'] == 'Obesity':
        df['bmi_category_Obesity'] = 1
    elif user_input['BMI Category'] == 'Overweight':
        df['bmi_category_Overweight'] = 1
    elif user_input['BMI Category'] == 'Underweight':
        df['bmi_category_Underweight'] = 1

    # Employment
    if user_input['Employment Status'] == 'Salaried':
        df['employment_status_Salaried'] = 1
    elif user_input['Employment Status'] == 'Self-Employed':
        df['employment_status_Self-Employed'] = 1

    return handle_scaling(user_input['Age'], df)


def handle_scaling(age, df):

    scaler_object = (
        scaler_young
        if age <= 25
        else scaler_rest
    )

    cols_to_scale = scaler_object['cols_to_scale']
    scaler = scaler_object['scaler']

    # If scaler expects income_level
    if 'income_level' in cols_to_scale:
        df['income_level'] = 0

    df[cols_to_scale] = scaler.transform(
        df[cols_to_scale]
    )

    if 'income_level' in df.columns:
        df.drop('income_level', axis=1, inplace=True)

    return df


def predict(user_input):

    input_df = preprocess_input(user_input)

    if user_input['Age'] <= 25:
        prediction = model_young.predict(input_df)
    else:
        prediction = model_rest.predict(input_df)

    return round(float(prediction[0]), 2)