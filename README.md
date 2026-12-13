# 🌾 Smart Crop & Fertilizer Recommendation System

An intelligent machine learning-based system that recommends optimal crops and fertilizers based on soil parameters and environmental conditions.

## 📋 Project Overview

This project uses machine learning to help farmers make data-driven decisions about:
1. **Crop Selection** - Recommends the best crop to plant based on soil nutrients (N, P, K), pH, temperature, humidity, and rainfall
2. **Fertilizer Recommendation** - Suggests appropriate fertilizers based on soil nutrient deficiencies

## 🗂️ Project Structure

```
SmartCropRecommendationSystem/
├── data/
│   ├── crop_data.csv           # Main dataset (2200 samples, 22 crops)
│   └── fertilizer_data.csv     # Fertilizer recommendations per crop
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory Data Analysis
│   └── 02_model_training.ipynb # Model comparison and training
├── src/
│   ├── app.py                  # Flask REST API
│   └── streamlit_app.py        # Streamlit web interface
├── models/
│   ├── crop_classifier.pkl     # Trained Random Forest model
│   ├── label_encoder.pkl       # Label encoder for crops
│   └── scaler.pkl              # Feature scaler
└── requirements.txt
```

## 🔬 Dataset Features

| Feature | Description | Range |
|---------|-------------|-------|
| N | Nitrogen content in soil (kg/ha) | 0-140 |
| P | Phosphorus content in soil (kg/ha) | 5-145 |
| K | Potassium content in soil (kg/ha) | 5-205 |
| temperature | Temperature in Celsius | 8-44°C |
| humidity | Relative humidity (%) | 14-99% |
| ph | Soil pH value | 3.5-9.9 |
| rainfall | Rainfall in mm | 20-298 |
| label | Crop type (target variable) |

## 🤖 Models Implemented & Compared

| Model | Test Accuracy | CV Score |
|-------|---------------|----------|
| **Random Forest** | **99.77%** | 99.49% |
| Naive Bayes | 99.55% | 99.38% |
| Decision Tree | 99.09% | 98.41% |
| XGBoost | 99.09% | 99.03% |
| Gradient Boosting | 98.86% | 98.69% |
| SVM | 98.41% | 97.90% |
| KNN | 97.05% | 97.05% |
| Logistic Regression | 96.82% | 96.42% |

## 📊 Results

The best performing model is **Random Forest** achieving **99.77% accuracy** on the test set.

### Feature Importance (Random Forest):
1. **Rainfall** - 23.1%
2. **Humidity** - 21.4%
3. **Potassium (K)** - 18.1%
4. **Phosphorus (P)** - 14.7%
5. **Nitrogen (N)** - 10.2%
6. **Temperature** - 7.3%
7. **pH** - 5.1%

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Notebooks
```bash
jupyter notebook notebooks/
```

### Running the Streamlit App
```bash
streamlit run src/streamlit_app.py
```

### Running the Flask API
```bash
python src/app.py
```

API Endpoints:
- `GET /predict/crop` - Get crop recommendation
- `GET /predict/fertilizer` - Get fertilizer recommendation

## 🛠️ Tech Stack

- **Python 3.9+**
- **Pandas, NumPy** - Data manipulation
- **Scikit-learn, XGBoost** - Machine learning
- **Matplotlib, Seaborn, Plotly** - Visualization
- **Flask** - REST API
- **Streamlit** - Web interface

## 📈 Future Improvements

- [ ] Add real-time IoT sensor integration
- [ ] Implement deep learning models
- [ ] Add crop disease prediction
- [ ] Mobile app development
- [ ] Weather API integration for dynamic recommendations

## 👨‍💻 Project Maintainer

Sara Mishra

## 📄 License

This project is for educational purposes.

## Original Project Credits

Adapted from [avid-developer/DSProj](https://github.com/avid-developer/DSProj).
The original application credits Dhruv Kaushik Thacker as its developer.
This copy is maintained by Sara Mishra.
