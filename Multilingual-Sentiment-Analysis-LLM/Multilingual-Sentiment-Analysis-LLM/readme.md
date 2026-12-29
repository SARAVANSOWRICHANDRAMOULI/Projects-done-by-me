# 🌍 Multi-Language Sentiment Analysis with LLM

## Project Overview

This project implements a **Multilingual Sentiment Analysis System using Large Language Models (LLMs)** to identify the emotional tone of text across multiple languages.

The system uses the Hugging Face Transformer model **cardiffnlp/twitter-xlm-roberta-base-sentiment** to classify text into three sentiment categories:

- Positive
- Negative
- Neutral

The project also incorporates traditional machine learning algorithms for performance comparison and provides an interactive web interface using Streamlit for real-time sentiment prediction.

## 🎯 Objectives

- Develop a multilingual sentiment analysis system.
- Analyze text written in English, Hindi, Spanish, and French.
- Implement NLP-based text preprocessing.
- Integrate a pretrained multilingual Transformer model.
- Compare traditional machine learning models with Transformer-based sentiment classification.
- Evaluate predictions using standard classification metrics.
- Develop an interactive Streamlit application.

## 🛠️ Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| NLP | NLTK, LangDetect |
| Deep Learning / LLM | Hugging Face Transformers |
| Transformer Model | XLM-RoBERTa |
| Machine Learning | Naive Bayes, Logistic Regression |
| Feature Extraction | TF-IDF |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Evaluation | Scikit-learn |

## 🧠 Models Implemented

### 1. Naive Bayes
A probabilistic machine learning classifier used as a baseline for sentiment classification.

### 2. Logistic Regression
A supervised machine learning algorithm used for text classification and comparison.

### 3. XLM-RoBERTa
A pretrained multilingual Transformer model used for contextual sentiment classification.

Model: `cardiffnlp/twitter-xlm-roberta-base-sentiment`

The model generates sentiment predictions along with confidence scores.

## 📊 Dataset Description

The project uses a balanced multilingual sentiment dataset containing **3,600 text samples**.

| Feature | Description |
|---|---|
| Total Samples | 3,600 |
| Languages | English, Hindi, Spanish, French |
| Sentiment Classes | Positive, Negative, Neutral |
| Positive Samples | 1,200 |
| Negative Samples | 1,200 |
| Neutral Samples | 1,200 |

Dataset columns:
- ID
- Language
- Text
- Sentiment

## ⚙️ Methodology

The project follows these stages:

1. **Data Acquisition:** Load the multilingual sentiment dataset.
2. **Language Detection:** Identify the language of text samples using LangDetect.
3. **Text Preprocessing:** Perform lowercase conversion, punctuation removal, special character removal, tokenization, and stopword removal.
4. **Feature Extraction:** Convert text into numerical representations using TF-IDF.
5. **Model Development:** Implement Naive Bayes and Logistic Regression.
6. **Transformer Integration:** Load the pretrained XLM-RoBERTa sentiment classification model.
7. **Prediction:** Generate sentiment labels and confidence scores.
8. **Evaluation:** Calculate accuracy, precision, recall, and F1-score.
9. **Visualization:** Generate confusion matrices, sentiment distributions, confidence distributions, and model comparison charts.
10. **Deployment:** Develop an interactive Streamlit web application.

## 📈 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The notebook also includes visual comparisons of traditional machine learning models and the Transformer-based model.

## 💻 Streamlit Web Application

An interactive web application is developed using Streamlit.

### Features

- Text input for sentiment analysis.
- Upload `.txt` files for sentiment prediction.
- Real-time sentiment classification.
- Confidence score display.
- Color-coded sentiment results.

### Sentiment Display

| Sentiment | Display |
|---|---|
| Positive | 🟢 Green |
| Neutral | 🟡 Yellow |
| Negative | 🔴 Red |

## 📁 Project Structure

```text
Multilingual-Sentiment-Analysis-LLM/
│
├── AIMLCZG519_TASK1_Group133.ipynb
│
├── app.py
│
├── balanced_multilingual_sentiment_3600.csv
│
├── Project Report.pdf
│
└── README.md
```

## 🚀 Installation and Execution

### Prerequisites

- Python 3.9 or higher
- Jupyter Notebook / JupyterLab
- Internet connection for downloading the pretrained Hugging Face model

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Multilingual-Sentiment-Analysis-LLM.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Multilingual-Sentiment-Analysis-LLM
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy nltk scikit-learn matplotlib seaborn transformers langdetect tf-keras sentencepiece streamlit
```

### Step 4: Run the Jupyter Notebook

```bash
jupyter notebook AIMLCZG519_TASK1_Group133.ipynb
```

Execute the notebook cells sequentially to perform preprocessing, model development, prediction, evaluation, and visualization.

### Step 5: Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

## ⚠️ Limitations

- Transformer models require additional computational resources.
- Inference may be slower compared to traditional machine learning models.
- Slang, informal expressions, and code-mixed languages may affect prediction accuracy.
- The notebook evaluates Transformer predictions on a selected sample of 300 records.
- The Streamlit application processes up to 512 characters per prediction.

## 🔮 Future Enhancements

- Improve sentiment classification for code-mixed languages.
- Expand the multilingual dataset with diverse real-world text.
- Optimize inference speed.
- Introduce additional Transformer architectures.
- Deploy the application on a cloud platform.
- Add batch sentiment analysis and downloadable prediction reports.

## 🏁 Conclusion

This project demonstrates the application of Natural Language Processing, traditional machine learning, and multilingual Transformer models for sentiment analysis.

By integrating XLM-RoBERTa with an interactive Streamlit interface, the system provides a practical approach to multilingual sentiment classification with confidence-based predictions.

## 👥 Project Contributors

**Group Number: 133**

| S.No | Name | BITS ID |
|---|---|---|
| 1 | Athar Ahmed | 2024AA05097 |
| 2 | Niladri Tanay Prusty | 2024AC05429 |
| 3 | Sandeep K. Acharya | 2024AD05086 |
| 4 | Chandramouli Saravan Sowri | 2024AD05098 |
| 5 | Akshay Viju Gund | 2024AD05480 |

**Course:** NLP Applications (AIMLCZG519)  
**Programme:** M.Tech Artificial Intelligence and Machine Learning  
**Institution:** BITS Pilani

---

*Developed as an academic project exploring multilingual NLP and Transformer-based sentiment analysis.*