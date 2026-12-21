# Student Performance Prediction System

A Python machine-learning internship project that estimates possible final exam marks
from study hours, attendance, previous marks, assignment completion and sleep hours.

## Requirements
- Python 3.10+
- Packages in `requirements.txt`

## Setup (Windows)
```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train model
```bash
python train_model.py
```
This prints MAE, RMSE and R² evaluation metrics and creates `student_model.pkl`.

## Run web application
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (normally http://localhost:8501).

## Files
- `app.py` — interactive Streamlit interface
- `train_model.py` — model training and evaluation
- `student_performance.csv` — synthetic sample dataset
- `student_model.pkl` — generated model file (created after training)
- `screenshots/` — sample interface/output previews
- `Project_Report.docx` — editable internship report
- `Internship_Project_Presentation.pptx` — presentation slides

## Method
Random Forest Regression; 80/20 train-test split; fixed random seed 42.
Metrics: Mean Absolute Error, Root Mean Squared Error and R².

## Important limitation
The supplied dataset is synthetic and designed for a reproducible demonstration.
It is not representative of real students. Do not use predictions for grading,
admissions, or other high-impact decisions. Replace it with a consented,
representative dataset before any real-world study.
