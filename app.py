import streamlit as st
import pickle
import pandas as pd

# Load model and preprocessing pickles
model = pickle.load(open("medicine_model.pkl", "rb"))
scaler = pickle.load(open("medicine_scaler.pkl", "rb"))
features = pickle.load(open("medicine_features.pkl", "rb"))

# Load separate categorical encoders
enc_medicine = pickle.load(open("enc_medicine.pkl", "rb"))
enc_condition = pickle.load(open("enc_condition.pkl", "rb"))
enc_gender = pickle.load(open("enc_gender.pkl", "rb"))

# Load dataset
df = pd.read_csv("medicine_truth_label_hackathon_updated.csv")

st.set_page_config(page_title="Medicine Truth Label AI", layout="centered")
st.title("💊 Medicine Truth Label AI")
st.write("Compare medicines honestly + predict adherence risk")

# ---- USER INPUT ----
st.subheader("Enter Patient Details")

user_age = st.number_input("Age", min_value=1, max_value=120, step=1)
user_gender = st.selectbox("Gender", ["Male", "Female"])
user_disease = st.selectbox("Disease", df["Condition_Treated"].unique())
user_medicine = st.selectbox("Medicine", df["Medicine_Name"].unique())

# ---- Encode inputs correctly ----
input_data = []
for f in features:
    if f == "Medicine_Name":
        input_data.append(enc_medicine.transform([user_medicine])[0])
    elif f == "Condition_Treated":
        input_data.append(enc_condition.transform([user_disease])[0])
    elif f == "Gender":
        input_data.append(enc_gender.transform([user_gender])[0])
    elif f == "Age":
        input_data.append(user_age)
    else:
        input_data.append(df[f].mean())

df_input = pd.DataFrame([input_data], columns=features)
scaled_input = scaler.transform(df_input)

# ---- Prediction ----
if st.button("Get Medicine Summary"):
    pred = model.predict(scaled_input)[0]

    # Adherence result
    if pred == 1:
        st.success("Adherence: Good (Patient will likely continue medicine)")
    else:
        st.error("Adherence: Poor (Patient may stop medicine early) ⚠")

    # ---- Medicine Summary Table ----
    st.subheader(f"🩺 Medicine comparison for disease: {user_disease}")

    filtered_df = df[df["Condition_Treated"] == user_disease]

    summary = filtered_df.groupby("Medicine_Name").agg({
        "Side_Effects_Severity": "mean",
        "Average_Price": "mean",
        "Medicine_Effectiveness_Score": "mean",
        "Dosage_mg": "mean"
    }).round(1)

    summary.rename(columns={
        "Side_Effects_Severity": "Avg_SideEffect_Risk",
        "Average_Price": "Avg_Price (₹)",
        "Medicine_Effectiveness_Score": "Avg_Effectiveness",
        "Dosage_mg": "Avg_Dosage_mg"
    }, inplace=True)

    st.dataframe(summary)

    # ---- Summary Text ----
    st.subheader("💡 Summary for patient:")
    for med, row in summary.iterrows():
        risk = row["Avg_SideEffect_Risk"]
        if risk <= 2:
            msg = "mild side effects and safer"
        elif risk <= 3.5:
            msg = "medium side effects, monitor health"
        else:
            msg = "strong side effects, be careful!"
        st.write(f"• {med}: {msg}")

    # ---- Chatbot Placeholder ----
    st.subheader("🤖 Chatbot for Lifestyle Advice")
    st.info("Chatbot will generate personalized lifestyle, diet plans, do’s/don’ts, tips and motivation based on age and disease.")
