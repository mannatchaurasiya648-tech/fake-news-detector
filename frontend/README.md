# Fake News Detector 🔍

A machine learning web application that analyzes news headlines and articles and classifies them as **FAKE**, **REAL**, or **MISLEADING**.

I built this project to explore how NLP and machine learning can be used to tackle the growing problem of misinformation online.

---

## 🖥️ Demo

Paste any news headline → click Analyze → get instant result with confidence score and explanation.

![Demo](frontend/demo.png)

---

## 💡 Why I Built This

Fake news spreads 6x faster than real news on social media. I wanted to build something practical that shows how AI can help identify misinformation. This project taught me the full pipeline — from raw text to a working web application.

---

## ⚙️ How It Works

1. User pastes a news headline or article into the web interface
2. The text gets cleaned — URLs removed, lowercase, stopwords removed, lemmatized
3. TF-IDF converts the cleaned text into numerical vectors
4. Logistic Regression classifies it as FAKE / REAL / MISLEADING
5. Result is returned with confidence score and plain-English explanation

---

## 🛠️ Tech Stack

| Layer | Technology | Why I Chose It |
|-------|-----------|----------------|
| ML Model | TF-IDF + Logistic Regression | Fast to train, 90%+ accuracy, no GPU needed |
| NLP | NLTK | Lightweight text preprocessing |
| Backend | FastAPI | Auto validation, built-in docs, fast |
| Frontend | HTML + CSS + JavaScript | Simple, no build step, works in any browser |
| Model Saving | joblib | Faster than pickle for sklearn models |

---

## 📁 Project Structure

```
fake-news-detector/
├── app/
│   ├── __init__.py       
│   ├── main.py           # FastAPI routes
│   ├── model.py          # Model loading and prediction
│   └── preprocess.py     # Text cleaning pipeline
├── train/
│   ├── train.py          # Training script
│   └── download_data.py  # Dataset helper
├── frontend/
│   └── index.html        # Web interface
├── models/               # Saved trained model
├── data/                 # Dataset folder
└── requirements.txt
```

---

## 🚀 Run It Locally

**1. Clone the repo**
```bash
git clone https://github.com/mannatchaurasiya648-tech/fake-news-detector.git
cd fake-news-detector
```

**2. Install dependencies**
```bash
pip install fastapi uvicorn scikit-learn joblib nltk pandas numpy python-multipart pydantic regex
```

**3. Train the model**
```bash
python train\train.py
```

**4. Start the backend**
```bash
uvicorn app.main:app --reload
```

**5. Open the frontend**

Open `frontend/index.html` in your browser. That's it!

---

## 📊 Model Performance

| Dataset Used | Samples | Accuracy |
|-------------|---------|----------|
| Demo data | 25 | ~40% (testing only) |
| FA-KES Dataset | 800+ | ~65% |
| Kaggle Fake News | 44,000 | ~92% |

> Best results come from the Kaggle Fake and Real News dataset with balanced classes.

---

## 🔌 API

**POST** `/predict`

Request:
```json
{
  "text": "Scientists discover new treatment for Alzheimer's disease"
}
```

Response:
```json
{
  "success": true,
  "label": "REAL",
  "confidence": 0.91,
  "confidence_label": "High",
  "explanation": "Uses neutral, measured language typical of credible reporting.",
  "processing_time_ms": 12.4
}
```

Interactive docs available at: `http://localhost:8000/docs`

---

## 📈 What I Learned

- How to build an end-to-end NLP pipeline from scratch
- How TF-IDF vectorization works and why bigrams matter
- How to serve a machine learning model as a REST API using FastAPI
- Why training data quality matters more than model complexity
- How to handle class imbalance using `class_weight='balanced'`

---

## 🔮 Future Improvements

- [ ] Fine-tune DistilBERT for higher accuracy (95%+)
- [ ] Add real-time news API integration (NewsAPI.org)
- [ ] Build a Chrome extension to flag articles while browsing
- [ ] Add LIME explainability to show which words influenced the prediction
- [ ] Deploy on Render or HuggingFace Spaces

---

## 📚 Dataset

- [FA-KES Dataset](https://github.com/several27/FakeNewsCorpus) — Syrian conflict fact-checking
- [Kaggle Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) — 44,000 general news articles
- [LIAR Dataset](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) — 12,836 political statements

---

## 👩‍💻 Author

**Mannat Chaurasiya**  
B.Tech CSE Student  
[GitHub](https://github.com/mannatchaurasiya648-tech)

---

*Built as part of my machine learning portfolio. Open to feedback and contributions!*
