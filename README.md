# Mental Wellness App

## Overview

The **Mental Wellness App** is a **Streamlit-based interactive application** designed to help individuals monitor, understand, and improve their mental well-being. By analyzing user inputs such as mood patterns, stress levels, coping strategies, and behaviors, the app provides **personalized predictions and insights** about the likelihood of seeking mental health treatment.

The app supports **single-user predictions** as well as **bulk predictions via CSV upload**, and includes visualizations to help users and stakeholders better understand model predictions.

---

## Features

1. **User Input Interface**

   * Gender, Occupation, Country, Self-Employment Status, Days Indoors.
   * Mental health indicators like family history, mood swings, coping struggles, social weakness, and care options.
   * User-friendly sidebar for seamless input collection.

2. **Predictions**

   * Predicts likelihood of seeking mental health treatment.
   * Supports **single-user prediction** and **bulk prediction** via CSV uploads.
   * Includes **styled preview** of predictions with color-coded labels for easy interpretation.
   * Downloadable CSV file with prediction results.

3. **Visualizations**

   * Prediction distribution (bar chart) for bulk data.
   * Age vs. prediction boxplots.
   * Work interference breakdown charts.
   * Global feature importance for model explainability.
   * **SHAP values** (optional) for local and global interpretability (skipped if NumPy/Numba version issues arise).

4. **Models Implemented**

   * **Logistic Regression** (best performing)
   * Random Forest Classifier
   * Neural Network (Sequential, Keras)
   * The app loads **pre-trained models** saved via `joblib` for inference.

5. **Explainability**

   * Feature importance visualization.
   * SHAP-based explainability for advanced users (tree or linear explainer depending on model type).

---

## Installation

### Prerequisites

* Python >= 3.10 (3.12 may cause SHAP/Numba issues)
* Streamlit
* Pandas, NumPy, Scikit-learn
* Matplotlib, Seaborn
* Keras/TensorFlow
* Joblib
* Optional: SHAP (for advanced explanations)

### Steps

1. Clone this repository:

   ```bash
   git clone <https://github.com/BenedictOuma/Mental-Wellness.git>
   ```
2. Create a virtual environment:

   ```bash
   python -m venv mentalwellness
   source mentalwellness/bin/activate   # Linux/Mac
   mentalwellness\Scripts\activate      # Windows
   ```
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:

   ```bash
   streamlit run app.py
   ```

---

## Usage

1. **Single Prediction**

   * Enter your details in the sidebar.
   * Click **Predict**.
   * View the prediction label: *Likely to Seek Treatment* or *Unlikely to Seek Treatment*.

2. **Bulk Prediction**

   * Upload a CSV file with required columns.
   * Preview the prediction results.
   * Download the results as a CSV file.

3. **Visualizations**

   * The app automatically generates visualizations for predictions:

     * Distribution charts
     * Age vs. Prediction
     * Work interference breakdown
     * Feature importance
     * Optional SHAP explanations

---

## Data Requirements

The app expects the following columns in the CSV for bulk prediction:

| Column Name                    | Type                  | Notes                   |
| ------------------------------ | --------------------- | ----------------------- |
| Gender                         | categorical           | Male/Female/Other       |
| Occupation                     | categorical           |                         |
| Country                        | categorical           |                         |
| self\_employed                 | categorical           | Yes/No                  |
| Days\_Indoors                  | categorical           | e.g., 0–7               |
| family\_history                | binary                | Yes/No                  |
| Changes\_Habits                | binary                | Yes/No/Maybe            |
| Mental\_Health\_History        | binary                | Yes/No/Maybe            |
| Mood\_Swings                   | binary                | Low/Medium/High         |
| Coping\_Struggles              | binary                | Yes/No                  |
| Social\_Weakness               | binary                | Yes/No/Maybe            |
| mental\_health\_interview      | binary                | Yes/No/Maybe            |
| care\_options                  | binary                | Yes/No/Not sure         |
| Optional: Age, work\_interfere | numerical/categorical | For visualizations only |

---

## App Structure

* **app.py**: Main Streamlit application.
* **Models & Metadata**:

  * `models/lr_model.joblib` – Logistic Regression model
  * `models/rfe_model.joblib` – Random Forest Classifier
  * `models/nn_model.h5` – Neural Network model
  * `models/preprocessing_metadata.pkl` – Feature info, encoders, and mapping
  * `models/dummy_encoder.joblib` – One-hot encoder
* **Assets**: 
  * `assets/logo.png`
  * `assets/Mental Health (Original) Dataset.csv`
* **Data**: Example dataset `Mental Wellness (Cleaned) Data.csv`

---

## Notes

* **SHAP**: Requires compatible versions of NumPy and Numba. On Python 3.12, SHAP may not work due to version incompatibilities. The app will skip SHAP gracefully in that case.
* **Best Model**: Logistic Regression showed the highest performance during evaluation. Random Forest and Neural Network are included for experimentation.
* **Visualization**: All plots are generated using Matplotlib and Seaborn; Streamlit handles rendering.

---

## License

This project is open-source and free to use for educational and research purposes.