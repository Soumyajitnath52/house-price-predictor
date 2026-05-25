# 🏠 House Price Predictor

An interactive machine learning web app built with **Streamlit** and **scikit-learn** that predicts residential property prices in real time.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Tab | What it shows |
|-----|--------------|
| 🔮 **Predict Price** | Adjust sliders for area, bedrooms, location score, pool, etc. and get an instant price estimate with a confidence range |
| 📊 **Model Performance** | R² score, MAE, actual-vs-predicted scatter, residuals histogram |
| 📈 **Data Insights** | Dataset stats, price distribution, area-vs-price scatter, sample data table |

## 🤖 Model

- **Algorithm:** Gradient Boosting Regressor (`sklearn.ensemble.GradientBoostingRegressor`)
- **Features:** Area, Bedrooms, Bathrooms, Property Age, Garage Spaces, Location Score, Floors, Pool
- **Training data:** 2,000 synthetically generated samples with realistic price correlations
- **Typical R²:** ~0.97+

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/soumyajitnath52/house-price-predictor.git
cd house-price-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

## 📦 Project Structure

```
house-price-predictor/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## 🌐 Deploy on Streamlit Cloud (Free)

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select this repo → `app.py` → **Deploy**

Done — your app is live in ~2 minutes!

## 📄 License

MIT © 2024 soumyajitnath52
