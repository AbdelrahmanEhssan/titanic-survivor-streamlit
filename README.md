# Titanic Survivor Predictor (Streamlit + Machine Learning)

An interactive machine learning web app that predicts whether a Titanic passenger would survive based on basic features such as age, class, and gender.

This project demonstrates the full ML workflow: data cleaning, model training, evaluation, saving the model, and deploying it in an interactive Streamlit interface.

---

## Project Overview

This application allows users to:

* Enter passenger information (age, class, gender)
* Predict survival outcome using a trained Decision Tree model
* View model probability estimates
* Explore how different features influence survival

The project showcases how classical machine learning models can be integrated into user-facing applications.

---

## Technologies Used

* **Python**
* **Pandas** – data processing & cleaning
* **Scikit-learn** – model training & evaluation
* **Streamlit** – interactive UI for predictions
* **Joblib** – model persistence

---

## Machine Learning Workflow

1. Load and clean the Titanic dataset
2. Handle missing values and encode categorical features
3. Train a Decision Tree classifier
4. Evaluate model using Accuracy and F1 score
5. Save the trained model to disk
6. Load the model in a Streamlit app for real-time predictions

---

## Run Locally

Clone the repository:

```bash
git clone https://github.com/AbdelrahmanEhssan/titanic-survivor-streamlit.git
cd titanic-survivor-streamlit
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Skills Demonstrated

* End-to-end ML pipeline development
* Data cleaning and preprocessing
* Model training and evaluation
* Saving/loading models for inference
* Building interactive ML applications

---

## Future Improvements

* Add more predictive features (fare, family members, embarkation port)
* Compare multiple models (Logistic Regression, Random Forest)
* Display confusion matrix and model metrics visually
* Deploy the app online

---

## About Me

I’m Abdelrahman Ehssan, a Computer Science student focusing on AI systems, machine learning, and intelligent applications.
This project is part of my journey toward building production-ready AI tools and data-driven applications.

🔗 GitHub: https://github.com/AbdelrahmanEhssan
🔗 LinkedIn: https://www.linkedin.com/in/abdelrahman-ehssan/
