
import gradio as gr
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"
MODEL_DIR = BASE_DIR / "notebooks" / "models"


# ==========================================
# 2. LOAD DATASET AND TRAINED MODELS
# ==========================================

df = pd.read_csv(DATA_PATH, sep=";")

habits_model = joblib.load(MODEL_DIR / "tree_habits.pkl")
academic_model = joblib.load(MODEL_DIR / "tree_academic.pkl")

TARGET = "G3"


# ==========================================
# 3. GET MODEL FEATURES
# ==========================================

def get_features(model, approach):

    features = getattr(model, "feature_names_in_", None)

    if features is not None:
        features = list(features)
    else:
        features = [
            col for col in df.columns
            if col != TARGET
        ]

        if approach == "habits":
            features = [
                col for col in features
                if col not in ["G1", "G2"]
            ]

    missing = [col for col in features if col not in df.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    return features


habits_features = get_features(habits_model, "habits")
academic_features = get_features(academic_model, "academic")


# ==========================================
# 4. CREATE INPUT COMPONENTS
# ==========================================

def create_input_component(feature):

    column = df[feature]

    if column.dtype == "object" or column.dtype.name == "category":

        choices = sorted(
            column.dropna().unique().tolist(),
            key=str
        )

        return gr.Dropdown(
            choices=choices,
            value=choices[0],
            label=feature,
            interactive=True
        )

    minimum = float(column.min())
    maximum = float(column.max())
    default = float(column.median())

    if minimum == maximum:
        return gr.Number(
            value=default,
            label=feature
        )

    return gr.Slider(
        minimum=minimum,
        maximum=maximum,
        value=default,
        step=1 if column.dtype.kind in "iu" else 0.1,
        label=feature,
        interactive=True
    )


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_grade(model, features, *values):

    student_data = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = model.predict(student_data)[0]

    prediction = max(0, min(20, float(prediction)))

    return f"""
### Predicted Final Grade (G3)

# {prediction:.2f} / 20

**Prediction generated successfully.**

This result is an estimate produced by the trained Decision Tree model.
"""


# ==========================================
# 6. CUSTOM CSS - LAVENDER & PURPLE
# ==========================================

custom_css = """

/* Main Background */

body,
.gradio-container {
    background: #F5EEFF !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}


/* Headings */

h1 {
    text-align: center;
    color: #3B176D !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #54218A !important;
}


/* Subtitle */

.subtitle {
    text-align: center;
    color: #7955A5 !important;
    font-size: 18px;
}


/* Text and Labels */

label {
    color: #54218A !important;
}

.prose,
.prose p,
.markdown-text,
.markdown-text p {
    color: #3B176D !important;
}


/* Tabs - Normal and Hover States */

button[role="tab"][aria-selected="false"],
button[role="tab"][aria-selected="false"]:hover {
    color: #54218A !important;
    background: #FFFFFF !important;
}

button[role="tab"][aria-selected="true"],
button[role="tab"][aria-selected="true"]:hover {
    color: #FFFFFF !important;
    background: #7C3AED !important;
}

/* Tab Text Visibility */

button[role="tab"][aria-selected="false"] *,
button[role="tab"][aria-selected="false"]:hover * {
    color: #54218A !important;
}

button[role="tab"][aria-selected="true"] *,
button[role="tab"][aria-selected="true"]:hover * {
    color: #FFFFFF !important;
}


/* Footer */

footer {
    display: none !important;
}

/* Fix bold Markdown text */

.prose strong,
.prose b,
.prose p strong,
.markdown-text strong {
    color: #3B176D !important;
}

/* Fix footer and prediction text */

.prose,
.prose p {
    color: #54218A !important;
}

"""


# ==========================================
# 7. CREATE GRADIO INTERFACE
# ==========================================

with gr.Blocks(
    title="Student Performance Prediction"
) as demo:

    gr.Markdown(
        """
        # Student Performance Prediction

        <div class="subtitle">
        Machine Learning Based Academic Performance Analysis
        </div>
        """
    )

    gr.Markdown(
        """
        Enter student information below to estimate
        the final academic grade (G3).
        """
    )


    # ======================================
    # APPROACH A - HABITS ONLY
    # ======================================

    with gr.Tab("Approach A - Habits Based"):

        gr.Markdown(
            "### Student Lifestyle and Study Habits\n"
            "Predict final performance using student habits "
            "without previous academic grades."
        )

        habits_inputs = []

        with gr.Row():

            chunk_size = (len(habits_features) + 2) // 3

            for start in range(0, len(habits_features), chunk_size):

                with gr.Column():

                    for feature in habits_features[start:start + chunk_size]:

                        component = create_input_component(feature)
                        habits_inputs.append(component)


        habits_button = gr.Button(
            "Predict Using Habits",
            variant="primary"
        )

        habits_output = gr.Markdown()

        habits_button.click(
            fn=lambda *values: predict_grade(
                habits_model,
                habits_features,
                *values
            ),
            inputs=habits_inputs,
            outputs=habits_output
        )


    # ======================================
    # APPROACH B - ACADEMIC + HABITS
    # ======================================

    with gr.Tab("Approach B - Academic Based"):

        gr.Markdown(
            "### Student Academic and Lifestyle Information\n"
            "Predict final performance using student habits "
            "along with previous grades G1 and G2."
        )

        academic_inputs = []

        with gr.Row():

            chunk_size = (len(academic_features) + 2) // 3

            for start in range(0, len(academic_features), chunk_size):

                with gr.Column():

                    for feature in academic_features[start:start + chunk_size]:

                        component = create_input_component(feature)
                        academic_inputs.append(component)


        academic_button = gr.Button(
            "Predict Using Academic Data",
            variant="primary"
        )

        academic_output = gr.Markdown()

        academic_button.click(
            fn=lambda *values: predict_grade(
                academic_model,
                academic_features,
                *values
            ),
            inputs=academic_inputs,
            outputs=academic_output
        )


    # ======================================
    # FOOTER
    # ======================================

    gr.Markdown(
        """
        ---

        **Student Performance Prediction | IML Research Project**

        Models: Decision Tree Regressor

        Target Variable: G3 (Final Grade)

        Dataset: UCI Student Performance Dataset
        """
    )


# ==========================================
# 8. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":

    print("Loading Student Performance Prediction App...")

    print("Habits Model Features:", len(habits_features))
    print("Academic Model Features:", len(academic_features))

    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="purple",
            secondary_hue="purple",
            neutral_hue="slate"
        ).set(
            body_background_fill="#F5EEFF",
            body_text_color="#321653",
            block_background_fill="#FFFFFF",
            block_border_color="#E5D5FA",
            input_background_fill="#FCFAFF",
            input_border_color="#D8C5F2",
            button_primary_background_fill="#7C3AED",
            button_primary_background_fill_hover="#6D28D9",
            button_primary_text_color="#FFFFFF"
        ),
        css=custom_css
    )
