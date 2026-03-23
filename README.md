# 🔍 TruthLens — Fake News Detector

A machine learning web application that detects fake news using **TF-IDF vectorization** and multiple **scikit-learn classifiers**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## 📁 Project Structure

```
fake-news-detector/
├── app.py                  # Flask backend (API + routes)
├── requirements.txt        # Python dependencies
├── .gitignore
│
├── model/
│   ├── train.py            # Train & save the ML model
│   ├── predict.py          # CLI prediction tool
│   └── best_fake_news_model.pkl   # (generated after training)
│
├── static/
│   ├── css/style.css       # Stylesheet
│   └── js/app.js           # Frontend logic
│
├── templates/
│   └── index.html          # Flask HTML template
│
├── data/
│   ├── sample_news.csv     # Sample dataset (20 rows)
│   └── README.md           # Dataset download instructions
│
└── notebooks/
    └── exploration.ipynb   # (optional) EDA notebook
```

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
cd fake-news-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
# Uses sample data (quick demo)
python model/train.py

# Or with the full WELFake dataset (recommended)
python model/train.py --data data/WELFake_Dataset.csv
```

### 4. Run the web app
```bash
python app.py
```
Open http://localhost:5000 in your browser.

---

## 🧠 How It Works

| Step | Description |
|------|-------------|
| **Preprocessing** | Lowercase, remove URLs, HTML, special characters |
| **TF-IDF** | 50,000-feature bigram vectorization with sublinear TF |
| **Classifiers** | Logistic Regression, Naive Bayes, Linear SVM, Random Forest |
| **Best Model** | Auto-selected by F1 score and saved as `.pkl` |
| **API** | Flask `/predict` endpoint returns verdict + confidence |

---

## 🌐 API Usage

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists discover new vaccine in clinical trials"}'
```

**Response:**
```json
{
  "verdict": "REAL",
  "confidence": 87.3,
  "label": 1,
  "text": "Scientists discover new vaccine in clinical trials"
}
```

---

## 💻 CLI Usage

```bash
# Single text
python model/predict.py --text "SHOCKING: Government hiding cure for cancer!!!"

# From file (one article per line)
python model/predict.py --file data/sample_news.csv
```

---

## 📊 Model Performance (WELFake Dataset)

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | ~98.5% | ~98.5% |
| Linear SVM | ~98.3% | ~98.3% |
| Naive Bayes | ~94.1% | ~94.0% |
| Random Forest | ~97.8% | ~97.8% |

> Results vary based on dataset and train/test split.

---

## 📦 Dataset

Download **WELFake** (72,134 articles) from Kaggle:
https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

Place `WELFake_Dataset.csv` in the `data/` folder before training.

---

## 🛠 Tech Stack

- **Backend:** Python, Flask, scikit-learn, joblib
- **Frontend:** HTML5, CSS3, Vanilla JS
- **ML:** TF-IDF + Logistic Regression / SVM / Naive Bayes / Random Forest

---

## 📄 License

MIT License — free to use and modify.
