
import os
import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_REPO_ID = "kolkivishal/GL-containerisation-model"
HF_TOKEN = os.getenv("HF_TOKEN")

@st.cache_resource
def load_model():
    model_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename="best_model.joblib",
                                  repo_type="model", token=HF_TOKEN)
    return joblib.load(model_path)

def main():
    st.title("Wellness Tourism Package - Purchase Predictor")
    model = load_model()

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", 18, 100, 35)
        type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
        city_tier = st.selectbox("City Tier", [1, 2, 3])
        occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        num_person_visiting = st.number_input("Number of Persons Visiting", 1, 10, 2)
        num_followups = st.number_input("Number of Followups", 0, 10, 3)
        duration_of_pitch = st.number_input("Duration of Pitch (minutes)", 1, 60, 15)
    with col2:
        product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
        preferred_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        num_trips = st.number_input("Number of Trips (avg/year)", 0, 20, 2)
        passport = st.selectbox("Holds Passport?", ["No", "Yes"])
        pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
        own_car = st.selectbox("Owns a Car?", ["No", "Yes"])
        num_children = st.number_input("Number of Children Visiting (<5 yrs)", 0, 5, 0)
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
        monthly_income = st.number_input("Monthly Income", 1000, 100000, 22000)

    if st.button("Predict"):
        input_df = pd.DataFrame([{
            "TypeofContact": type_of_contact, "Occupation": occupation, "Gender": gender,
            "ProductPitched": product_pitched, "MaritalStatus": marital_status, "Designation": designation,
            "Age": age, "CityTier": city_tier, "DurationOfPitch": duration_of_pitch,
            "NumberOfPersonVisiting": num_person_visiting, "NumberOfFollowups": num_followups,
            "PreferredPropertyStar": preferred_star, "NumberOfTrips": num_trips,
            "Passport": 1 if passport == "Yes" else 0, "PitchSatisfactionScore": pitch_score,
            "OwnCar": 1 if own_car == "Yes" else 0, "NumberOfChildrenVisiting": num_children,
            "MonthlyIncome": monthly_income,
        }])
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        if prediction == 1:
            st.success(f"Likely to PURCHASE the package (confidence: {probability:.1%})")
        else:
            st.warning(f"Unlikely to purchase the package (confidence: {1 - probability:.1%})")

if __name__ == "__main__":
    main()
