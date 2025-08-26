import numpy as np
import pandas as pd
import joblib
import streamlit as st
import base64
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import tensorflow 
from keras.models import load_model 
from sklearn.preprocessing import StandardScaler

# =========================
#  APP STYLING
# =========================
st.set_page_config(
    page_title="Mental Wellness App",
    page_icon="assets/logo.png",
    layout="wide"
)

# Custom CSS for color effects
st.markdown(
    """
    <style>
        /* Background gradient */
        .stApp {
            background: linear-gradient(to right, #e0f7fa, #f1f8e9);
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(to bottom, #f1f8e9, #e8f5e9);
        }
        /* Titles */
        h1, h2, h3 {
            color: #2e7d32;
        }
        /* Prediction result */
        .prediction {
            font-size: 22px;
            font-weight: bold;
            color: #1565c0;
            background-color: #bbdefb;
            padding: 10px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
#  LOAD MODEL & DATA
# =========================
try:
    model = joblib.load('models/lr_model.joblib')
    metadata = joblib.load('models/preprocessing_metadata.pkl')
    encoder = joblib.load('models/dummy_encoder.joblib')
    binary_cols = metadata["binary_cols"]
    cat_columns = metadata["cat_columns"]
    yes_no_map = metadata["yes_no_map"]
    final_columns = metadata["final_columns"]
except Exception as e:
    st.error(f'failed to load model or preprocessing tools: {e}')
    st.stop()

try:
    data = pd.read_csv('Mental Wellness (Cleaned) Data.csv')
except Exception as e:
    st.error(f'failed to load the dataset: {e}')
    st.stop()

# =========================
#  LOGO DISPLAY
# =========================
logo_path = "assets/logo.png"

# Convert logo to Base64
def get_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

logo_base64 = get_base64(logo_path)

# Main page
st.markdown(
    f"""
    <div style="text-align: center;">
        <img src="data:image/png;base64,{logo_base64}" width="200">
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.markdown(
    f"""
    <div style="text-align: center;">
        <img src="data:image/png;base64,{logo_base64}" width="150">
    </div>
    """,
    unsafe_allow_html=True
)

# =========================
#  APP CONTENT
# =========================
# Custom CSS for centering text
st.markdown(
    """
    <style>
    .centered {
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Wrap your text with the centered class
st.markdown('<h1 class="centered">Mental Wellness App</h1>', unsafe_allow_html=True)
st.markdown('<h3 class="centered">Your Path to Better Mental Health</h3>', unsafe_allow_html=True)
st.markdown('<h3 class="centered">Track • Understand • Improve</h3>', unsafe_allow_html=True)
st.markdown(
    '<p class="centered">The Mental Wellness App helps you take charge of your well-being. '
    'By analyzing mood patterns, stress levels, coping strategies, and behaviors, '
    'it provides personalized insights and recommendations to guide you toward a healthier mind.</p>',
    unsafe_allow_html=True
)

st.sidebar.header('Please input your Details')

# Options
category_options = {
    "family_history": ['No', 'Yes'],
    "Changes_Habits": ['No', 'Yes', 'Maybe'],
    "Mental_Health_History": ['Yes', 'No', 'Maybe'],
    "Mood_Swings": ['Medium', 'Low', 'High'],
    "Coping_Struggles": ['No', 'Yes'],
    "Social_Weakness": ['Yes', 'No', 'Maybe'],
    "mental_health_interview": ['No', 'Maybe', 'Yes'],
    "care_options": ['Not sure', 'No', 'Yes']
}
gender_options = sorted(data['Gender'].unique())
occupation_options = sorted(data['Occupation'].unique())
country_options = sorted(data['Country'].unique())
self_employed_options = sorted(data['self_employed'].unique())
days_indoor_options = sorted(data['Days_Indoors'].unique())

# Sidebar inputs
Gender = st.sidebar.selectbox('Gender', gender_options)
Occupation = st.sidebar.selectbox('Occupation', occupation_options)
Country = st.sidebar.selectbox('Country', country_options)
self_employed = st.sidebar.selectbox('Self Employed', self_employed_options)
Days_Indoors = st.sidebar.selectbox('Days Indoors', days_indoor_options)
family_history = st.sidebar.selectbox("Family History", category_options["family_history"])
Changes_Habits = st.sidebar.selectbox("Changes in Habits", category_options["Changes_Habits"])
Mental_Health_History = st.sidebar.selectbox("Mental Health History", category_options["Mental_Health_History"])
Mood_Swings = st.sidebar.selectbox("Mood Swings", category_options["Mood_Swings"])
Coping_Struggles = st.sidebar.selectbox("Coping Struggles", category_options["Coping_Struggles"])
Social_Weakness = st.sidebar.selectbox("Social Weakness", category_options["Social_Weakness"])
mental_health_interview = st.sidebar.selectbox("Mental Health Interview", category_options["mental_health_interview"])
care_options = st.sidebar.selectbox("Care Options", category_options["care_options"])

# Build input dataframe
input_dict = {
    "family_history": yes_no_map[family_history],
    "Changes_Habits": yes_no_map[Changes_Habits],
    "Mental_Health_History": yes_no_map[Mental_Health_History],
    "Mood_Swings": yes_no_map[Mood_Swings],
    "Coping_Struggles": yes_no_map[Coping_Struggles],
    "Social_Weakness": yes_no_map[Social_Weakness],
    "mental_health_interview": yes_no_map[mental_health_interview],
    "care_options": yes_no_map[care_options],
    "Gender": Gender,
    "Occupation": Occupation,
    "Country": Country,
    "self_employed": self_employed,
    "Days_Indoors": Days_Indoors
}
input_df = pd.DataFrame([input_dict])

cat_columns = ['Gender', 'Occupation', 'Country', 'self_employed', 'Days_Indoors']
input_df = pd.get_dummies(input_df, columns=cat_columns)

# Add missing cols
for col in final_columns:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[final_columns]

# Prediction
if st.sidebar.button("Predict"):
    prediction = model.predict(input_df)[0]
    prediction_label = "Likely to Seek Treatment" if prediction == 1 else "Unlikely to Seek Treatment"

    st.subheader("Prediction")
    st.markdown(f'<div class="prediction">{prediction_label}</div>', unsafe_allow_html=True)

# =========================
#  BULK PREDICTION (CSV UPLOAD)
# =========================
st.subheader("Bulk Prediction via CSV")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        # --- Column Validation & Debug Preview ---
        uploaded_file.seek(0)
        raw_csv = uploaded_file.read().decode("utf-8")
        st.code(raw_csv, language="csv")   # show raw text of uploaded file
        uploaded_file.seek(0)  # reset pointer so we can re-read with pandas

        # Read uploaded CSV
        user_data = pd.read_csv(uploaded_file)

        # Ensure required columns exist
        missing_cols = [col for col in cat_columns + binary_cols if col not in user_data.columns]
        if missing_cols:
            st.error(f"Uploaded file is missing required columns: {missing_cols}")
        else:
            # Map yes/no/maybe fields
            for col in binary_cols:
                if col in user_data.columns:
                    user_data[col] = user_data[col].map(yes_no_map)

            # One-hot encode categorical columns
            user_data = pd.get_dummies(user_data, columns=cat_columns)

            # Add missing columns
            for col in final_columns:
                if col not in user_data.columns:
                    user_data[col] = 0

            # Reorder to match training
            user_data = user_data[final_columns]

            # Predictions
            predictions = model.predict(user_data)
            prediction_labels = [
                "Likely to Seek Treatment" if p == 1 else "Unlikely to Seek Treatment"
                for p in predictions
            ]

            # Attach predictions to original dataframe
            uploaded_file.seek(0)
            result_df = pd.read_csv(uploaded_file)  # reload to keep original format
            result_df["Prediction"] = prediction_labels

            # --- Styled Preview ---
            def highlight_predictions(val):
                if val == "Likely to Seek Treatment":
                    return "background-color: #d4edda; color: #155724; font-weight: bold;"  # green
                elif val == "Unlikely to Seek Treatment":
                    return "background-color: #f8d7da; color: #721c24; font-weight: bold;"  # red
                return ""

            st.write("### Preview of Predictions (first 5 rows)")
            styled_df = result_df.head().style.applymap(highlight_predictions, subset=["Prediction"])
            st.dataframe(styled_df, use_container_width=True)

            # --- Download Button ---
            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions as CSV",
                data=csv,
                file_name="predictions.csv",
                mime="text/csv",
            )

            st.success("Predictions generated successfully! Preview shown above.")
    except Exception as e:
        st.error(f"Error processing file: {e}")

# ========================
# VISUALIZATION SECTION
# ========================
st.markdown("## Prediction Insights & Visualizations")

# Determine features to use for visualization
if 'result_df' in locals():  # bulk predictions
    X_vis = result_df.copy()
    if 'Prediction' in X_vis.columns:
        X_vis = X_vis.drop(columns=['Prediction'])
elif 'input_df' in locals():  # single prediction
    X_vis = input_df.copy()
else:
    X_vis = None

# Ensure all model columns exist
if X_vis is not None:
    for col in final_columns:
        if col not in X_vis.columns:
            X_vis[col] = 0
    X_vis = X_vis[final_columns]

    # 1. Prediction Distribution (if result_df exists)
    if 'result_df' in locals():
        st.write("### Prediction Distribution")
        fig, ax = plt.subplots()
        result_df["Prediction"].value_counts().plot(kind="bar", ax=ax, color=["#4CAF50", "#F44336"])
        ax.set_ylabel("Count")
        ax.set_xlabel("Prediction")
        ax.set_title("Prediction Counts")
        st.pyplot(fig)

        # 2. Age vs Prediction (if Age available)
        if "Age" in result_df.columns:
            st.write("### Age Distribution by Prediction")
            fig, ax = plt.subplots()
            sns.boxplot(x="Prediction", y="Age", data=result_df, palette="Set2", ax=ax)
            ax.set_title("Age vs Prediction")
            st.pyplot(fig)

        # 3. Work Interference Breakdown
        if "work_interfere" in result_df.columns:
            st.write("### Work Interference vs Predictions")
            cross_tab = pd.crosstab(result_df["work_interfere"], result_df["Prediction"])
            st.bar_chart(cross_tab)

    # 4. Feature Importance (Global Model Explainability)
    st.write("### Global Feature Importance")
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=X_vis.columns).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x=importances[:15], y=importances.index[:15], palette="viridis", ax=ax)
        ax.set_title("Top 15 Features Influencing Predictions")
        st.pyplot(fig)
    else:
        st.info("Feature importance not available for this model.")

    # 5. SHAP Values (Advanced Explainability)
    try:
        import shap
        shap_available = True
    except ImportError:
        shap_available = False
        st.warning("SHAP explanations unavailable due to NumPy/Numba version issues.")

    if shap_available and X_vis is not None:
        st.write("### SHAP Explanations (per prediction)")
        try:
            # Choose appropriate explainer
            if 'RandomForest' in str(type(model)) or 'DecisionTree' in str(type(model)):
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.LinearExplainer(model, X_vis, feature_dependence="independent")

            shap_values = explainer.shap_values(X_vis)

            # Global SHAP summary
            st.write("#### Global SHAP Summary")
            fig, ax = plt.subplots()
            shap.summary_plot(shap_values, X_vis, plot_type="bar", show=False)
            st.pyplot(fig, clear_figure=True)

            # Example row explanation
            st.write("#### Example Row Explanation")
            example_row = X_vis.iloc[[0]]  # always first row
            if hasattr(explainer, "expected_value") and isinstance(shap_values, list):
                # tree explainer returns list for classification
                shap.force_plot(explainer.expected_value[1], shap_values[1][0, :], example_row, matplotlib=True, show=False)
            else:
                shap.force_plot(
                    explainer.expected_value,
                    shap_values[0] if isinstance(shap_values, list) else shap_values,
                    example_row,
                    matplotlib=True,
                    show=False
                )
            st.pyplot(bbox_inches='tight', dpi=120, clear_figure=True)

        except Exception as e:
            st.warning(f"SHAP explanation could not be generated: {e}")
    else:
        st.info("SHAP visualizations skipped.")

else:
    st.info("No prediction data available to generate visualizations.")