# Data Preprocessing Pipeline for Racism Detection

## 1. Overview

The goal of preprocessing is to transform raw social media comments into structured input suitable for transformer-based models such as BERT and HateBERT.

Social media data is highly noisy and unstructured, containing slang, emojis, abbreviations, and inconsistent formatting. Proper preprocessing is essential to improve model performance and robustness.

---

## 2. Data Sources (Datasets)

We use multiple social media datasets to ensure robustness and reduce bias:

### 2.1 Davidson Hate Speech Dataset (Twitter)
Link: https://github.com/t-davidson/hate-speech-and-offensive-language

- ~25,000 tweets
- Labels: hate speech / offensive / neutral

Reason:
Widely used benchmark dataset with realistic social media language.

---

### 2.2 HateXplain Dataset
Link: https://huggingface.co/datasets/hatexplain

- Social media comments (Twitter/Reddit style)
- Includes hate labels and human explanations

Reason:
Provides high-quality annotations and explainability, useful for transformer models.

---

### 2.3 ETHOS Hate Speech Dataset
Link: https://github.com/intelligence-csd-auth-gr/Ethos-Hate-Speech-Dataset

- Annotated hate speech data
- Includes racism, religion, nationality categories

Reason:
Contains explicit racism labels, making it highly relevant for this project.

---

### 2.4 YouTube Comments (Custom Dataset)
Link: https://developers.google.com/youtube/v3

- Collected via YouTube Data API
- Real-world user comments

Reason:
Provides real-world evaluation data with informal and noisy language.

---

### 2.5 TikTok Comments (Optional)

- Collected via scraping or research tools

Reason:
Represents modern social media language with slang and short-form content.

---

## 3. Challenges in Raw Data

Raw comments contain:

- inconsistent casing ("GO BACK", "go back")
- emojis and special characters
- URLs and hashtags
- spelling mistakes
- informal language and slang
- class imbalance (few racist comments)

---

## 4. Preprocessing Pipeline

### 4.1 Text Cleaning

We perform minimal but essential cleaning:

- remove URLs
- remove HTML tags
- normalize whitespace
- optional emoji removal or conversion

We avoid aggressive cleaning to preserve context.

---

### 4.2 Lowercasing

We convert all text to lowercase:

Example:
"GO BACK TO YOUR COUNTRY" → "go back to your country"

---

### 4.3 Tokenization (BERT Tokenizer)

We use BERT WordPiece tokenizer:

Example:
"antiimmigrant" → ["anti", "##immigrant"]

This helps handle rare and unseen words.

---

### 4.4 No Stemming / No Lemmatization

We do NOT apply stemming or lemmatization.

Reason:
Transformer models rely on full word forms and context.

---

### 4.5 Stopwords

We do NOT remove stopwords.

Reason:
They are important for meaning.

Example:
"they are welcome" vs "they are not welcome"

---

### 4.6 Named Entity Recognition (Optional)

We detect:

- ethnic groups
- nationalities
- religions

Used for:
- analysis
- explainability

---

### 4.7 Handling Class Imbalance

We use:

- class weighting (primary)
- optional oversampling

We avoid heavy undersampling to prevent data loss.

---

### 4.8 Dataset Splitting

We split data into:

- Train: 70%
- Validation: 15%
- Test: 15%

---

## 5. Feature Representation

We use:

- BERT embeddings
- HateBERT embeddings

These capture contextual meaning.

---

## 6. Handling Hallucinations

To reduce hallucinations:

- use real labeled datasets
- validate across multiple datasets
- avoid synthetic-only data
- compare model outputs

---

## 7. Design Choices

- minimal preprocessing for transformers
- no stemming or stopword removal
- use multiple datasets to reduce bias
- focus on real-world data

---

## 8. Expected Outcome

The preprocessing pipeline ensures:

- clean and consistent input
- preserved semantic meaning
- compatibility with transformer models
- strong generalization to real-world data