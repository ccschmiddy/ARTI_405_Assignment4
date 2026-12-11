import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Breast Cancer Classification Predictor",
    page_icon="🩺",
    layout="centered",
)

st.title("Breast Cancer Classification Predictor")
st.write(
    "Enter values from 1 to 10 for each of the nine cell features below and click "
    "**Predict** to classify the sample as **Benign** or **Malignant**."
)

st.warning(
    "**Disclaimer** This application is developed for educational purposes only. This model is not inteneded for clinical diagnosis or treatment, it is only an educational prediction model."
)

@st.cache_resource
def load_model(path: str = "app/model.joblib"):
    return joblib.load(path)
try:
    model = load_model()
except Exception as exc:
    st.error(f"Failed to load model from `app/model.joblib`: {exc}")
    st.stop()

st.subheader("Input Features")

col1, col2 = st.columns(2)

with col1:
    clump_thickness = st.slider("Clump Thickness", min_value=1, max_value=10, value=5)
    uniformity_cell_size = st.slider(
        "Uniformity of Cell Size", min_value=1, max_value=10, value=5
    )
    uniformity_cell_shape = st.slider(
        "Uniformity of Cell Shape", min_value=1, max_value=10, value=5
    )
    marginal_adhesion = st.slider(
        "Marginal Adhesion", min_value=1, max_value=10, value=5
    )
    single_epithelial_cell_size = st.slider(
        "Single Epithelial Cell Size", min_value=1, max_value=10, value=5
    )

with col2:
    bare_nuclei = st.slider("Bare Nuclei", min_value=1, max_value=10, value=1)
    bland_chromatin = st.slider("Bland Chromatin", min_value=1, max_value=10, value=3)
    normal_nucleoli = st.slider("Normal Nucleoli", min_value=1, max_value=10, value=1)
    mitoses = st.slider("Mitoses", min_value=1, max_value=10, value=1)

feature_order = [
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
]

input_df = pd.DataFrame(
    [[
        clump_thickness,
        uniformity_cell_size,
        uniformity_cell_shape,
        marginal_adhesion,
        single_epithelial_cell_size,
        bare_nuclei,
        bland_chromatin,
        normal_nucleoli,
        mitoses,
    ]],
    columns=feature_order,
)

label_map = {2: "Benign", 4: "Malignant", 0: "Benign", 1: "Malignant"}

if st.button("Predict", type="primary"):
    raw_prediction = model.predict(input_df)[0]
    if isinstance(raw_prediction, str):
        prediction_text = raw_prediction.strip().capitalize()
    else:
        prediction_text = label_map.get(int(raw_prediction), str(raw_prediction))

    st.subheader("Prediction")
    if prediction_text == "Malignant":
        st.error(f"**Predicted Classification:** {prediction_text}")
    else:
        st.success(f"**Predicted Classification:** {prediction_text}")