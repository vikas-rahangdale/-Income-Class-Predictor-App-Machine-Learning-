import streamlit as st  
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
# loading of  the trained model
model = joblib.load('best_model.pkl')    
scaler = joblib.load('scaler.pkl')

# streamlit app 

st.title('Income Prediction App')
st.image("INCOME_EVL.png", width=500)
st.write("Fill in the details below to predict whether an individual's income exceeds $50K per year. ")

# numeric input fields
age = st.number_input('Age', min_value=17, max_value=90, value=30)
fnlwgt = st.number_input('Final Weight', min_value=1, value=100000)
education_num = st.number_input('Education Number', min_value=1, max_value=20, value=10)
hours_per_week = st.number_input('Hours per Week', min_value=1, max_value=100, value=40)
capital_gain = st.number_input('Capital Gain', min_value=0, value=0)
capital_loss = st.number_input('Capital Loss', min_value=0, value=0)    

# categorical input fields
workclass = st.selectbox('Workclass', ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov', 'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'])  
education = st.selectbox('Education', ['Bachelors', 'Some-college', '11th', 'HS-grad', 'Prof-school', 'Assoc-acdm', 'Assoc-voc', '9th', '7th-8th', '12th', 'Masters', '1st-4th', '10th', 'Doctorate', '5th-6th', 'Preschool'])
marital_status = st.selectbox('Marital Status', ['Married-civ-spouse    ', 'Divorced', 'Never-married', 'Separated', 'Widowed', 'Married-spouse-absent', 'Married-AF-spouse'])
occupation = st.selectbox('Occupation', ['Tech-support', 'Craft-repair', 'Other-service', 'Sales', 'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing', 'Transport-moving', 'Priv-house-serv', 'Protective-serv', 'Armed-Forces'])
relationship = st.selectbox('Relationship', ['Wife', 'Own-child', 'Husband  ', 'Not-in-family', 'Other-relative', 'Unmarried'])     
sex = st.selectbox('Sex', ['Female', 'Male'])

# predict button
if st.button('Predict'):
    # encoding of categorical variables
    workclass_mapping = {'Private': 0, 'Self-emp-not-inc': 1, 'Self-emp-inc': 2, 'Federal-gov': 3, 'Local-gov': 4, 'State-gov': 5, 'Without-pay': 6, 'Never-worked': 7} 
    education_mapping = {'Bachelors': 0, 'Some-college': 1, '11th': 2, 'HS-grad': 3, 'Prof-school': 4, 'Assoc-acdm': 5, 'Assoc-voc': 6, '9th': 7, '7th-8th': 8, '12th': 9, 'Masters': 10, '1st-4th': 11, '10th': 12, 'Doctorate': 13, '5th-6th': 14, 'Preschool': 15}
    marital_status_mapping = {'Married-civ-spouse    ': 0, 'Divorced': 1, 'Never-married': 2, 'Separated': 3, 'Widowed': 4, 'Married-spouse-absent': 5, 'Married-AF-spouse': 6}
    occupation_mapping = {'Tech-support': 0, 'Craft-repair': 1, 'Other-service': 2, 'Sales': 3, 'Exec-managerial': 4, 'Prof-specialty': 5, 'Handlers-cleaners': 6, 'Machine-op-inspct': 7, 'Adm-clerical': 8, 'Farming-fishing': 9, 'Transport-moving': 10, 'Priv-house-serv': 11, 'Protective-serv': 12, 'Armed-Forces': 13}
    relationship_mapping = {'Wife': 0, 'Own-child': 1, 'Husband  ': 2, 'Not-in-family': 3, 'Other-relative': 4, 'Unmarried': 5}
    sex_mapping = {'Female': 0, 'Male': 1}  
    

    input_data = np.array([[age, fnlwgt, education_num, hours_per_week, capital_gain, capital_loss,
                            workclass_mapping[workclass], education_mapping[education], marital_status_mapping[marital_status], occupation_mapping[occupation], relationship_mapping[relationship], sex_mapping[sex]]])
    
    # scale the input data
    try:
        input_data_scaled = scaler.transform(input_data)
    except Exception as e:
        st.error(f"Error in scaling input data: {e}")
        st.stop()


    # Prediction
    prediction = model.predict(input_data_scaled)[0]

    # Display the result
    if prediction == 1:
        st.success("The model predicts that the individual's income exceeds $50K per year.")
    else:
        st.info("The model predicts that the individual's income does not exceed $50K per year.")   
        


