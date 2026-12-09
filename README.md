# Explainable Risk-Aware Hybrid Intrusion Detection System

A modular, Python-based intrusion detection system that combines **machine learning** and **deep learning** models, assigns a **risk score** to each detected intrusion, and uses **SHAP** to explain why a prediction was made.

Final-year B.E. (Computer Science & Engineering) team project, Jawaharlal Darda Institute of Engineering & Technology, Yavatmal (Sant Gadge Baba Amravati University), 2025–2026.

## Problem

Traditional signature-based intrusion detection systems only catch known attacks. Many ML/DL systems that replace them have three gaps:

- A single model often does not generalise across attack types and datasets.
- Deep learning models behave as black boxes, so analysts cannot see why traffic was flagged.
- Most systems only output "normal" or "malicious", with no sense of how severe an attack is.

This project addresses all three: a hybrid model for accuracy, SHAP for transparency, and risk scoring for prioritisation.

## Features

- **Data preprocessing:** cleaning, handling missing values, encoding categorical features, normalisation and class balancing
- **Feature selection** to reduce dimensionality and improve learning efficiency
- **Machine learning models:** Random Forest and Logistic Regression
- **Deep learning model:** LSTM to capture temporal patterns in network traffic
- **Hybrid decision engine** that combines ML and DL predictions (weighted voting / rule-based logic) into a final classification
- **Risk-aware scoring** based on prediction confidence, attack type and model agreement
- **Explainability:** SHAP global and instance-level explanations of model decisions

## Workflow

```
Benchmark datasets (CIC-IDS2017 / NSL-KDD)
        |
Data preprocessing (cleaning, encoding, normalisation, class balancing)
        |
Feature selection
        |
Model training:  Random Forest + Logistic Regression  |  LSTM
        |
Hybrid decision engine  -->  Risk scoring
        |
SHAP explainability
        |
Result visualisation
```

## Datasets

- [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)
- [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)

The datasets are large and are not included in this repository. Download them from the links above.

## Tech stack

Python, Pandas, NumPy, scikit-learn, TensorFlow/Keras, SHAP, Flask

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset (see Datasets above) and place it in a data/ folder

# 3. Train the models
python train.py

# 4. Start the web interface
python app.py
```

## Project structure

- `app.py` – Flask web interface for uploading data and viewing results
- `train.py` – trains the machine learning and deep learning models
- `config.py` – project settings
- `modules/`, `utils/` – preprocessing, modelling and helper code
- `notebooks/` – experiments and analysis
- `templates/`, `static/` – web interface pages and assets

## Publication

*Explainable Risk-Aware Hybrid Intrusion Detection System Using ML and DL*, International Journal of Scientific Research in Science and Technology (IJSRST), Vol. 13, Issue 2, 2026. DOI: [10.32628/IJSRST2613317](https://doi.org/10.32628/IJSRST2613317)

## Team

Group project by Yukta P. Dabke, Sakshi V. Bagde, Avantika D. Deshmukh, **Vaishnavi V. Khodke** and Manisha V. Dubey.

Guide: Prof. S. R. Jathe, Department of Computer Science & Engineering, JDIET, Yavatmal.

## Future work

- Real-time detection on live network traffic
- Advanced architectures such as CNN, GRU, Transformers or attention-based models
- Richer risk scoring using asset value, attack history and threat intelligence
- Combining multiple explainability techniques
- Docker-based deployment and automated response to high-risk intrusions
