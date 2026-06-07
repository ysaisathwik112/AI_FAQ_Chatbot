# 🤖 AI FAQ Chatbot

> Industry-grade intelligent FAQ matching chatbot powered by NLP, TF-IDF, N-gram, and semantic similarity — deployable on Streamlit Cloud.

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 NLP Preprocessing | Lowercase, punctuation removal, stopwords, lemmatization |
| 🔍 TF-IDF Matching | Fast cosine similarity on TF-IDF vectors |
| 📐 N-gram Matching | Count vectorizer with unigrams, bigrams, trigrams |
| 🌐 Semantic Search | Sentence Transformers (optional, install separately) |
| 💬 Chat Interface | Beautiful chat bubbles with confidence badges |
| 📊 Analytics Dashboard | Plotly charts — category breakdown, score distribution |
| 📚 FAQ Browser | Search and filter the full knowledge base |
| 📁 Custom Dataset | Upload CSV / Excel / JSON at runtime |
| 📥 Export | Download chat history and query logs as CSV |
| ☁️ Deployment Ready | Streamlit Cloud, Render, Hugging Face Spaces |

---

## 🗂️ Project Structure

```
FAQ_Chatbot/
├── app.py                  # Main Streamlit application
├── data/
│   └── faq_dataset.csv     # Default FAQ knowledge base (38 FAQs)
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py    # NLP text preprocessing pipeline
│   ├── similarity.py       # Matching engines (TF-IDF, Count, Semantic)
│   └── helpers.py          # Data loading, export, stats helpers
├── models/                 # Reserved for saved model artifacts
├── assets/                 # Static assets (images, icons)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Clone / Download

```bash
git clone https://github.com/your-username/faq-chatbot.git
cd faq-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ☁️ Deployment

### Streamlit Cloud (Recommended)

1. Push the project to a public GitHub repository.
2. Log in at [share.streamlit.io](https://share.streamlit.io).
3. Click **New app** → select your repo → set `app.py` as the main file.
4. Click **Deploy**. Done!

### Render

1. Create a new **Web Service** on [render.com](https://render.com).
2. Connect your GitHub repo.
3. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Deploy.

### Hugging Face Spaces

1. Create a new **Space** with the **Streamlit** SDK.
2. Upload all project files.
3. The Space auto-builds from `requirements.txt`.

---

## 📦 Optional: Semantic Search (Sentence Transformers)

For the **Advanced / Semantic Search** method:

```bash
pip install sentence-transformers
```

The app auto-detects the library and enables the semantic option in the dropdown.

---

## 📁 Custom FAQ Dataset Format

Your CSV/Excel/JSON must have at minimum:

| question | answer | category *(optional)* |
|---|---|---|
| What is AI? | AI is... | Technology |

- Missing `category` column → defaults to "General"
- Duplicate questions are automatically removed
- Empty rows are dropped

---

## 🔧 NLP Pipeline

```
Raw Query
  → lowercase
  → remove punctuation
  → remove special characters
  → tokenize
  → remove stopwords
  → lemmatize (WordNet)
  → rejoin → preprocessed string
  → vectorize (TF-IDF / Count / Sentence Embedding)
  → cosine similarity vs all FAQs
  → return best match + confidence %
```

---

## 📄 License

MIT License — free to use for academic projects, portfolios, and commercial products.
