import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import numpy as np
import streamlit as st

# Load the trained model and encoders
import tensorflow as tf
model = load_model('model.h5', compile=False)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy']
)


le = pickle.load(open('le.pkl', 'rb'))
ohe = pickle.load(open('ohe.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.title('💼 Customer Churn Prediction App')

st.write("Fill in the details below and click **Predict** to know whether the customer is likely to churn or not.")

# User Inputs
geography = st.selectbox('🌍 Geography', ohe.categories_[0])
gender = st.selectbox('🧍 Gender', le.classes_)
age = st.slider('🎂 Age', 18, 92, 30)
balance = st.number_input('🏦 Balance', min_value=0.0, step=100.0)
credit_score = st.number_input('💳 Credit Score', min_value=300, max_value=1000, step=10)
estimated_salary = st.number_input('💰 Estimated Salary', min_value=0.0, step=100.0)
tenure = st.slider('📅 Tenure (Years with Bank)', 0, 10, 3)
num_of_products = st.slider('📦 Number of Products', 1, 4, 1)
has_cr_card = st.selectbox('💳 Has Credit Card', [0, 1])
is_active_member = st.selectbox('✅ Is Active Member', [0, 1])

#| Parameter                           | Meaning                                                                                 |
#| ----------------------------------- | --------------------------------------------------------------------------------------- |
#| `'Geography'`                       | Display text shown in the Streamlit app beside the dropdown box.            |
#| `onehot_encoder_geo.categories_[0]` | List of options shown inside the dropdown (e.g., `['France', 'Spain', 'Germany']`). |

# We saved an OneHotEncoder earlier which stores all categories in categories_.
# categories_ is a list of arrays — since you only encoded one column (Geography), you take the first array (index [0]).
# So this dropdown shows all possible geography names from your training data.


# Predict Button
if st.button('🔍 Predict Churn'):
    # Prepare input data
    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [le.transform([gender])[0]],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # One-hot encode Geography
    geo_encoded = ohe.transform([[geography]]).toarray()
    geo_encoded_df = pd.DataFrame(geo_encoded, columns=ohe.get_feature_names_out(['Geography']))

    # Combine encoded columns with input data
    input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

    # Scale input
    input_data_scaled = scaler.transform(input_data)

    # Predict churn
    prediction = model.predict(input_data_scaled)
    prediction_proba = prediction[0][0]

    # Display Results
    st.subheader("📊 Prediction Result")
    st.write(f'**Churn Probability:** {prediction_proba:.2%}')

    if prediction_proba > 0.5:
        st.error('🚨 The customer is **likely to churn.**')
    else:
        st.success('✅ The customer is **not likely to churn.**')

    st.caption("Model prediction based on trained ANN using TensorFlow 2.10.1")
