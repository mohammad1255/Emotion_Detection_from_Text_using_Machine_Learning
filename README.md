# Emotion Detection from Text using Machine Learning

A machine learning project for classifying emotions from text. The notebook applies text preprocessing, converts cleaned text into numerical features, trains multiple classifiers, and compares their performance using standard classification metrics.

## Project Overview

The goal of this project is to predict the emotion expressed in a text sentence. The dataset contains **20,000 text samples** with six emotion classes:

- anger
- fear
- joy
- love
- sadness
- surprise

The workflow includes data loading, text cleaning, feature extraction, model training, evaluation, and interactive prediction.

## Features

- Text preprocessing pipeline:
  - emoji replacement
  - punctuation and number removal
  - tokenization
  - stopword removal
  - lemmatization
- Feature extraction using:
  - CountVectorizer
  - TF-IDF
- Multiple machine learning models:
  - Support Vector Machine using `SGDClassifier`
  - Logistic Regression
  - Random Forest Classifier
  - XGBoost Classifier
  - Multinomial Naive Bayes
  - Decision Tree Classifier
- Evaluation with accuracy, precision, recall, F1-score, classification report, and confusion matrix
- Final interactive prediction cell for testing custom text inputs

## Project Structure

```text
Emotion_Detection_from_Text_using_Machine_Learning/
│
├── Dataset/
│   ├── text_emotions.csv
│   └── emojis.txt
│
├── Emotion_Detection_from_Text.ipynb
├── requirements.txt
└── README.md
```

## Dataset

The main dataset file is:

```text
Dataset/text_emotions.csv
```

It contains two columns:

| Column | Description |
|---|---|
| `content` | The input text sentence |
| `sentiment` | The emotion label |

Dataset size used in the notebook:

```text
20,000 rows × 2 columns
```

## Methodology

### 1. Data Loading

The dataset is loaded into a pandas DataFrame and basic information about the columns and class distribution is explored.

### 2. Text Preprocessing

Each text sample is cleaned through several steps:

1. Replace emojis with textual meaning.
2. Remove punctuation and numbers.
3. Convert text to lowercase.
4. Tokenize each sentence into words.
5. Remove English stopwords.
6. Apply lemmatization to normalize words.

### 3. Feature Extraction

The cleaned text is transformed into numerical vectors using:

- **CountVectorizer** to represent word occurrence counts.
- **TF-IDF** to give higher importance to meaningful words and reduce the weight of very frequent words.

### 4. Model Training

The dataset is split into:

```text
70% training data
30% testing data
```

Six machine learning models are trained and evaluated.

## Model Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Support Vector Machine | 89.600% | 88.431% | 83.540% | 85.675% |
| XGBoost Classifier | 88.833% | 85.796% | 85.048% | 85.386% |
| Decision Tree Classifier | 86.683% | 82.902% | 84.045% | 83.434% |
| Logistic Regression | 86.200% | 88.072% | 76.612% | 80.847% |
| Random Forest Classifier | 78.750% | 77.836% | 74.240% | 75.805% |
| Multinomial Naive Bayes | 67.633% | 85.565% | 43.058% | 43.572% |

The best overall accuracy in the notebook is achieved by the **Support Vector Machine** model.

## Requirements

Install the required Python packages:

```bash
pip install -r requirements.txt
```

Main libraries used:

- pandas
- numpy
- matplotlib
- seaborn
- nltk
- scikit-learn
- xgboost
- jupyter

## How to Run

1. Clone the repository:

```bash
git clone <repository-url>
cd Emotion_Detection_from_Text_using_Machine_Learning
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the notebook:

```bash
jupyter notebook Emotion_Detection_from_Text.ipynb
```

4. Run the notebook cells in order.

The notebook reads the dataset from:

```python
Dataset/text_emotions.csv
Dataset/emojis.txt
```

## Prediction

At the end of the notebook, there is an interactive prediction section that accepts custom text and returns the predicted emotion from each trained model.

Example:

```text
What's in your mind: I am very happy today
Emotion using SVM: joy
```

To stop the prediction loop, type:

```text
nothing
```

## Evaluation Metrics

The project uses the following metrics:

| Metric | Meaning |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | How many predicted samples of a class were correct |
| Recall | How many actual samples of a class were correctly detected |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Shows correct and incorrect predictions for each class |

## Notes

- The notebook compares traditional machine learning classifiers for text emotion classification.
- TF-IDF features are used as the main numerical representation of text.
- The model performance may vary slightly depending on package versions and random splitting.

## License

This project is provided for educational and research purposes.
