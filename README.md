# ✈️ US Flight Fare Prediction
<<<<<<< HEAD

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-regression-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)

**Live demo:** 

## Project Description

This project predicts the price of a one-way US domestic flight ticket (`total_fare`, USD) from tabular data. A Feedforward Neural Network is compared with XGBoost and two other models, and the predictions are explained with SHAP. It was built for the Machine Learning final exam (UAP), Informatics, UMM.

**Dataset:** [Flight Prices (Expedia)](https://www.kaggle.com/datasets/dilwong/flightprices) by dilwong on Kaggle, file `itineraries.csv` (about 82 million rows).
=======
### Tabular Regression with Neural Network, XGBoost and Explainable AI

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-regression-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red?logo=streamlit&logoColor=white)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20R²-0.756-brightgreen" alt="Best R2">
  <img src="https://img.shields.io/badge/Best%20MAE-%2460-brightgreen" alt="Best MAE">
  <img src="https://img.shields.io/badge/Models-4-blue" alt="Models">
  <img src="https://img.shields.io/badge/Rows-150K-purple" alt="Rows">
</div>

---

## 📋 Table of Contents
- [Project Description](#-project-description)
- [Installation Steps](#-installation-steps)
- [Model Description](#-model-description)
- [Results and Analysis](#-results-and-analysis)
- [Live Demo Link](#-live-demo-link)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)

---

## 🎯 Project Description

This project predicts the price of a one-way US domestic flight ticket (`total_fare`, USD) from tabular data. A Feedforward Neural Network is compared with XGBoost and two other models, and the predictions are explained with SHAP. It was built for the Machine Learning final exam (UAP), Informatics, UMM.

### 📦 Dataset

**Source:** [Flight Prices (Expedia)](https://www.kaggle.com/datasets/dilwong/flightprices) by dilwong on Kaggle, file `itineraries.csv` (about 82 million rows).
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

| Step | Result |
|---|---|
| Random sampling (0.75% of each 1-million-row chunk) | 616,041 rows |
| Cleaning | 614,642 rows |
| Random subset used for modeling | 150,000 rows, 19 columns |

Cleaning steps:
- Removed exact duplicates, non-coach tickets, invalid fares and invalid durations
- Converted `travelDuration` (for example `PT9H20M`) to hours
- Set `stops` to the number of legs minus one
- Took the airline of the first leg and grouped airlines below 1% into `Other`

<<<<<<< HEAD
### Exploratory Data Analysis
=======
### 🔎 Exploratory Data Analysis
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

The fare is right-skewed: the median is about $304, the mean $338 and the maximum $3,408.

![Fare distribution](figures/eda_fare.png)

Average fares are highest close to departure and for June flights.

![Fare over time](figures/eda_time.png)

![Distance and duration](figures/eda_distance_duration.png)

<<<<<<< HEAD
## Installation Steps
=======
---

## 🚀 Installation Steps
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

```bash
git clone https://github.com/Navylal/Flight-Price-Prediction.git
cd Flight-Price-Prediction

python -m venv .venv
.venv\Scripts\activate          # Windows
<<<<<<< HEAD
=======
# source .venv/bin/activate     # Linux / macOS
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

pip install -r requirements.txt
streamlit run app.py
```

The trained models are included in `model/`, so the app runs without retraining. To retrain, run `notebooks/clean data.ipynb` and then `notebooks/modelling.ipynb` (written for Google Colab, adjust the data paths).

<<<<<<< HEAD
## Model Description
=======
---

## 🏗️ Model Description
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

**Features (50 columns):** stops, duration, distance, a missing-distance flag, basic economy flag, days before departure, departure and arrival hour, day of week, month, and one-hot origin, destination and airline.

Missing distances (7.5%) are filled with the route median from the training data. `seats_remaining`, `airlines_count`, `is_refundable`, the ID and the raw dates are not used.

**Split:** 80/20, grouped by `legId` so the same flight leg is never in both train and test.

<<<<<<< HEAD
=======
### 🔄 Pipeline

```
Raw itineraries (~82M rows)
    ↓  random sampling
616,041 rows
    ↓  cleaning
614,642 rows
    ↓  random subset
150,000 rows → 50 features
    ↓  80/20 split by legId
Ridge | XGBoost | Random Forest | Neural Network
    ↓
SHAP explanation → Streamlit app
```

### 🧠 Neural Network Architecture

```
Input (50 features)
    ↓
Dense(128, ReLU) → Dropout(0.1)
    ↓
Dense(64, ReLU)
    ↓
Dense(32, ReLU)
    ↓
Dense(1, linear)  → fare
```

### 📚 Models Compared

>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073
| Model | Description |
|---|---|
| Ridge | Linear baseline |
| XGBoost (default) | Gradient boosted trees |
| XGBoost (tuned) | Randomized search with GroupKFold, used in the app |
| Random Forest | Bagged trees |
| Feedforward NN | Dense 128-64-32 (ReLU), dropout 0.1, Adam, MSE loss, standardized inputs and target |

![Neural network loss](figures/loss_fnn.png)

<<<<<<< HEAD
## Results and Analysis
=======
---

## 📊 Results and Analysis
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

| Model | MAE (USD) | RMSE (USD) | R² | MAPE |
|---|---|---|---|---|
| **XGBoost (tuned)** | **60.03** | **93.00** | **0.756** | **20.07%** |
| Random Forest | 64.78 | 99.34 | 0.721 | 22.22% |
| Feedforward NN | 65.64 | 98.84 | 0.724 | 22.71% |
| XGBoost (default) | 65.67 | 98.59 | 0.725 | 22.49% |
| Ridge (baseline) | 92.06 | 129.82 | 0.524 | 33.85% |

- Tuned XGBoost has about 35% lower MAE than the linear baseline, which suggests non-linear effects and feature interactions.
- The neural network is close to default XGBoost. It was not tuned with a parameter search, so the comparison with tuned XGBoost is not fully equal.
- Expensive tickets (above about $1,000) are often predicted too low.

<<<<<<< HEAD
![Actual vs predicted](figures/actual_vs_predicted.png)

### Split check (default XGBoost)
=======
### 📈 R² Comparison

```
XGBoost (tuned)    ██████████████████████████████  0.756
XGBoost (default)  █████████████████████████████   0.725
Feedforward NN     █████████████████████████████   0.724
Random Forest      █████████████████████████████   0.721
Ridge              █████████████████████           0.524
```

### ⚖️ Strengths and Weaknesses

| Model | ✅ Strengths | ⚠️ Weaknesses |
|---|---|---|
| XGBoost (tuned) | Lowest error, fast SHAP | Price curve over days is not smooth |
| Random Forest | Little tuning needed | Large model file, not used in the app |
| Feedforward NN | Small model file, smooth curve | Not tuned, can differ a lot on rare routes |
| Ridge | Simple and fast | Misses non-linear patterns |

![Actual vs predicted](figures/actual_vs_predicted.png)

### 🧪 Split check (default XGBoost)
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

| Split | MAE | R² |
|---|---|---|
| Random | 65.22 | 0.727 |
| Grouped by `legId` | 65.67 | 0.725 |
| Time-based | 63.61 | 0.715 |

The three results are close, so leakage between train and test appears to be small.

<<<<<<< HEAD
### Feature ablation (default XGBoost)
=======
### ✂️ Feature ablation (default XGBoost)
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

| Removed group | MAE | R² |
|---|---|---|
| None | 65.67 | 0.725 |
| Flight date (day of week, month) | 75.26 | 0.655 |
| Airline | 72.89 | 0.667 |
| Route (origin, destination) | 72.36 | 0.674 |
| Basic economy flag | 72.09 | 0.686 |
| Distance | 67.42 | 0.712 |
| Days before departure | 68.08 | 0.713 |
| Duration | 65.77 | 0.724 |

<<<<<<< HEAD
### Error analysis

![Error analysis](figures/error_analysis.png)

### Explainable AI (SHAP)
=======
### 🔍 Error analysis

![Error analysis](figures/error_analysis.png)

### 💡 Explainable AI (SHAP)
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

Distance, basic economy and flight month are the three most influential features in both XGBoost and the neural network. The neural network SHAP values are in standardized units, not USD.

![SHAP XGBoost](figures/shap_xgb_beeswarm.png)

![SHAP neural network](figures/shap_nn_beeswarm.png)

![SHAP days before departure](figures/shap_dependence_days_left.png)

<<<<<<< HEAD
### Limitations
=======
### 🚧 Limitations
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073

- US domestic flights only (16 airports), one booking site, searches from April to October 2022, prices in USD. The results do not generalize to Indonesia or other seasons.
- American, Delta and United make up about 79% of the sample.
- The predicted value is the price shown at search time, not the final transaction price.
- Some route and airline combinations have very few rows, and the two models can disagree strongly there. The app shows a warning above 30% difference.

<<<<<<< HEAD
## Live Demo Link

_add the Streamlit link here_
=======
---

## 🌐 Live Demo Link

_add the Streamlit link here_

### 🎨 App Features
- Fare prediction from two models side by side
- Fare curve by days before departure
- SHAP explanation for each prediction
- Warning when the two models disagree by more than 30%

---

## 📁 Project Structure

```
Flight-Price-Prediction/
├── .streamlit/config.toml     # app theme
├── figures/                   # plots used in this README
├── model/                     # trained models and lookup tables
├── notebooks/
│   ├── clean data.ipynb
│   └── modelling.ipynb
├── results/                   # metric tables (CSV)
├── app.py                     # Streamlit app
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies Used

![TensorFlow](https://img.shields.io/badge/TensorFlow-orange?logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-blue?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-darkblue?logo=pandas&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-red?logo=streamlit&logoColor=white)

---

<div align="center">

**Machine Learning Final Exam (UAP) · Informatics, University of Muhammadiyah Malang**

GitHub: [@Navylal](https://github.com/Navylal)

</div>
>>>>>>> e30d9c1227b35311c2ca58430351ab70603d5073
