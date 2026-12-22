
# Breast Cancer Prediction System

### An Interactive Machine Learning Approach to Breast Tumour Classification

A machine learning project that uses clinical tumour measurements to classify breast tumours as **benign or malignant**. The project combines predictive modelling with an interactive Streamlit application to make model predictions accessible through a simple user interface.

[**Launch Live Application**](https://group3bcpresictionsystem.streamlit.app/) | [**View Source Code**](https://github.com/MissPrecB/Precious-Bobie-Ansah)

---

## Project Overview

Breast cancer classification involves distinguishing between benign and malignant tumours using relevant diagnostic measurements. This project explores how supervised machine learning can support this classification process.

Using the Wisconsin Diagnostic Breast Cancer dataset, the project applies machine learning techniques to develop a predictive model and presents its functionality through an interactive web application.

## Project Objectives

- Explore diagnostic features associated with breast tumour classification.
- Develop and evaluate supervised machine learning models.
- Identify a suitable predictive model based on evaluation results.
- Build an interactive application for demonstrating model predictions.

## Dataset

**Wisconsin Diagnostic Breast Cancer (WDBC) Dataset**

The dataset contains numerical features computed from digitised images of fine needle aspirates (FNA) of breast masses.

These measurements describe characteristics of cell nuclei, including:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal dimension

The target variable represents two classifications: benign and malignant.

## Methodology

The project follows a structured machine learning workflow:

1. **Data Preparation:** Loading and preparing the dataset for analysis.
2. **Preprocessing:** Applying feature scaling to support model development.
3. **Model Development:** Training and comparing supervised classification algorithms.
4. **Model Evaluation:** Assessing predictive performance using appropriate evaluation metrics.
5. **Model Selection:** Saving the selected model and fitted scaler for application use.
6. **Deployment:** Integrating the trained model into an interactive Streamlit application.

## Machine Learning Models

The project explores supervised classification techniques, including:

- Support Vector Machine (SVM)
- Other classification algorithms implemented in the training script.

The Support Vector Machine model achieved approximately **98% accuracy** in the reported evaluation.

## Application Features

The Streamlit application provides:

- An interactive interface for entering tumour measurements.
- Automated preprocessing of input features.
- Prediction of benign or malignant classifications.
- Visual summaries and exploratory charts.
- A dedicated histogram chart tab for exploring feature distributions.

## Technologies Used

| Technology | Application |
|---|---|
| Python | Model development and application logic |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and preprocessing |
| Streamlit | Interactive web application |
| Matplotlib / Seaborn | Data visualisation |

*Confirm that every listed library is present in your project dependencies.*

## Project Structure

```text
Precious-Bobie-Ansah/
│
├── app.py
├── breast_cancer_prediction.py
├── breast_cancer_model.pkl
├── scaler.pkl
├── requirements.txt
├── Breast_Cancer_Prediction_Guide.md
└── README.md
```

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/MissPrecB/Precious-Bobie-Ansah.git
cd Precious-Bobie-Ansah
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Important Note

This application is an educational machine learning project and is not intended to replace professional medical assessment, clinical diagnosis or treatment decisions.

## Author

**Precious Bobie Ansah**

Statistician | Data & Risk Analytics

Interested in applying statistical methods, machine learning and data analytics to practical problems and better decision-making.

[GitHub](https://github.com/MissPrecB) | [LinkedIn](https://www.linkedin.com/in/missprecb/)

---

*Developed as a machine learning capstone project.*
