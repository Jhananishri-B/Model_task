import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from imblearn.over_sampling import SMOTE


@st.cache_data
def load_data():
    df = pd.read_csv("random_3000_rows.csv")  
    return df

df = load_data()

df["RainTomorrow"] = df["RainTomorrow"].map({"Yes": 1, "No": 0})
df["RainToday"] = df["RainToday"].map({"Yes": 1, "No": 0})

X = df.drop(columns=["RainTomorrow", "Date", "Location", "WindGustDir", "WindDir9am", "WindDir3pm"])
y = df["RainTomorrow"]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

st.title("🌧️ Rain Prediction App (Random Forest)")
st.write("This app predicts whether it will rain tomorrow or not.")

st.subheader("Model Performance on Test Data")
st.write(f"✅ Accuracy  : {accuracy:.4f}")
st.write(f"✅ F1 Score  : {f1:.4f}")
st.write(f"✅ Precision : {precision:.4f}")
st.write(f"✅ Recall    : {recall:.4f}")

st.subheader("Enter Weather Details")

input_data = {}
for col in X.columns:
    input_data[col] = st.number_input(f"Enter {col}", value=float(X[col].mean()))

user_df = pd.DataFrame([input_data])


if st.button("Predict"):
    prediction = rf.predict(user_df)[0]
    if prediction == 1:
        st.success("🌧️ Yes, it will rain tomorrow!")
    else:
        st.info("☀️ No, it will not rain tomorrow.")
