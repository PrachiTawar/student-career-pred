
import gradio as gr
import joblib
import numpy as np

# -----------------------------------------------------
# 1. LOAD MODEL AND ENCODERS
# -----------------------------------------------------
print("🔹 Loading model and encoders...")

# Load your model from the given path
model_artifacts = joblib.load("career_success_model.pkl")

# Extract objects from dictionary
model = model_artifacts["model"]
le_education = model_artifacts["le_education"]
le_gender = model_artifacts["le_gender"]
le_career = model_artifacts["le_career"]

print("✅ Model and encoders loaded successfully!")

# -----------------------------------------------------
# 2. DEFINE PREDICTION FUNCTION
# -----------------------------------------------------
def predict_career_success(age, education, cgpa, gender, skills,
                           risk_taking, networking, career_goal):
    """Predict student's career success likelihood."""

    try:
        # Encode categorical inputs
        education_encoded = le_education.transform([education])[0]
        gender_encoded = le_gender.transform([gender])[0]
        career_encoded = le_career.transform([career_goal])[0]

        # Prepare feature vector
        features = np.array([[
            age, education_encoded, cgpa, gender_encoded,
            skills, risk_taking, networking, career_encoded
        ]])

        # Predict
        prediction = model.predict(features)[0]

        # Handle confidence safely
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)[0]
            confidence = f"{max(probability) * 100:.2f}%"
        else:
            confidence = "N/A"

        # Prediction message
        result = (
            "✅ YES - Likely to reach career goal"
            if prediction == 1
            else "❌ NO - May face challenges"
        )

        # Generate personalized insights
        insights = []
        if cgpa < 2.5:
            insights.append("⚠️ Low CGPA may be a limiting factor.")
        if skills < 5:
            insights.append("⚠️ Consider improving technical skills.")
        if networking < 5:
            insights.append("⚠️ Networking skills need development.")
        if risk_taking < 4 and career_goal == "Entrepreneur":
            insights.append("⚠️ Entrepreneurship requires higher risk tolerance.")
        if not insights:
            insights.append("✨ Strong overall profile!")

        insight_text = "\n".join(insights)

        return result, confidence, insight_text

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return "Error occurred", "N/A", str(e)

# -----------------------------------------------------
# 3. BUILD GRADIO INTERFACE
# -----------------------------------------------------
education_levels = list(le_education.classes_)
genders = list(le_gender.classes_)
career_goals = list(le_career.classes_)

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
        # 🎯 Student Career Success Prediction System
        Predict whether a student is **likely to achieve their career goal** based on profile indicators.
    """)

    with gr.Row():
        with gr.Column():
            age = gr.Slider(18, 35, value=22, label="Age")
            education = gr.Dropdown(education_levels, label="Highest Education Level", value=education_levels[0])
            cgpa = gr.Slider(2.0, 4.0, value=3.0, step=0.1, label="CGPA")
            gender = gr.Dropdown(genders, label="Gender", value=genders[0])
            skills = gr.Slider(1, 10, value=7, label="Technical Skills (1-10)")
            risk_taking = gr.Slider(1, 10, value=6, label="Risk Taking Ability (1-10)")
            networking = gr.Slider(1, 10, value=7, label="Networking Skills (1-10)")
            career_goal = gr.Dropdown(career_goals, label="Career Goal", value=career_goals[0])

            submit = gr.Button("🚀 Predict Career Success")

        with gr.Column():
            result = gr.Textbox(label="Prediction Result", interactive=False)
            confidence = gr.Textbox(label="Confidence Level", interactive=False)
            insights = gr.Textbox(label="Insights & Suggestions", lines=6, interactive=False)

    submit.click(
        predict_career_success,
        inputs=[age, education, cgpa, gender, skills, risk_taking, networking, career_goal],
        outputs=[result, confidence, insights]
    )

    gr.Markdown("""Developed by **Prachi Tawar** 💡 | Powered by Random Forest + Gradio

            ---
            ### ℹ️ About This Model
            - **Algorithm:** Random Forest Classifier
            - **Training Data:** 1000+ synthetic student profiles
            - **Features:** Age, Education, CGPA, Gender, Skills, Risk-taking, Networking, Career Goal
            - **Accuracy:** ~85-90% on test data

            **Note:** This is a predictive model for educational purposes. Actual career success depends on many factors.
            """)


# -----------------------------------------------------
# 4. LAUNCH APP
# -----------------------------------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
  # share=True gives you a public URL
