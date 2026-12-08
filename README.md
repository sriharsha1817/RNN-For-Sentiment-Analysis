# RNN for Sentiment Analysis

A Recurrent Neural Network (RNN) built with PyTorch to classify IMDB movie reviews as **positive** or **negative**.

## Dataset

- **Source:** [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (Kaggle)
- 50,000 reviews → 49,582 after deduplication
- Balanced binary labels: `positive` / `negative`

## Project Structure

```
RNN_project/
├── RNN_for_sentimentanalysis.ipynb   # Main notebook
├── IMDB Dataset.csv                  # Dataset (download from Kaggle)
└── README.md
```

## Preprocessing Pipeline

1. Lowercase conversion
2. HTML tag removal
3. URL removal
4. Punctuation removal
5. Stopword removal (NLTK)
6. Stemming (Porter Stemmer)
7. Label encoding (`positive` → 1, `negative` → 0)
8. TF-IDF vectorization (top 5000 features)

## Model Architecture

```
Input (5000-dim TF-IDF vector)
  → RNN (hidden_size=128, num_layers=1)
  → Linear (128 → 1)
  → Sigmoid
```

- Loss: `BCELoss`
- Optimizer: `Adam`
- Epochs: 10
- Batch size: 64

## Results

| Metric   | Value  |
|----------|--------|
| Accuracy | ~85.2% |

## Setup & Usage

1. Clone the repo:
   ```bash
   git clone https://github.com/sriharsha1817/RNN-For-Sentiment-Analysis.git
   cd RNN-For-Sentiment-Analysis
   ```

2. Install dependencies:
   ```bash
   pip install pandas nltk scikit-learn torch
   ```

3. Download NLTK data (run once):
   ```python
   import nltk
   nltk.download("punkt")
   nltk.download("punkt_tab")
   nltk.download("stopwords")
   ```

4. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` in the project folder.

5. Run `RNN_for_sentimentanalysis.ipynb` end to end.

## Requirements

```
pandas
nltk
scikit-learn
torch
```
