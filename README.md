Student Career Prediction System

A machine learning–based web application that predicts whether a student is likely to achieve career success based on academic performance and skill-related inputs. The application is built using Python and deployed as a live web app.

Live Demo
https://huggingface.co/spaces/Prach-404/Student-Career-Prediction/tree/main

Project Overview
This project uses a trained machine learning model to analyze student attributes such as marks and skills and predict the likelihood of career success. The model is integrated into an interactive web interface that allows users to input values and receive predictions in real time.

The application is deployed on cloud infrastructure using Hugging Face Spaces, making it accessible publicly without any local setup.

Tech Stack
- Python  
- Gradio
- Machine Learning (Scikit-learn)  
- Git & GitHub  
- Hugging Face Spaces (Cloud Deployment)

⚙️ How It Works
1. User enters academic and skill-related inputs through the web interface.
2. The trained machine learning model processes the input data.
3. The application outputs a prediction indicating career success probability.

Run Locally
Clone the repository
```bash
git clone https://github.com/PrachiTawar/student-career-pred.git
cd student-career-pred

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py



