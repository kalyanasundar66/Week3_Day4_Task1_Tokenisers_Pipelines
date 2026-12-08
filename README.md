# Task 1 – Tokenisers and Pipelines

**Week 3 – Day 4 | Hugging Face Transformers**

## 1. Objective

The objective of this task is to understand text tokenization, sub-word tokenization, and pretrained NLP pipelines using the Hugging Face Transformers library.

## 2. Technologies Used

- Python
- Hugging Face Transformers
- PyTorch
- DistilBERT Tokenizer
- Pretrained NLP Models

## 3. Tasks Implemented

### Task 1: Tokenization using AutoTokenizer

Loaded the pretrained tokenizer:

`distilbert-base-uncased`

Implemented tokenization for three sample sentences and displayed:

- Tokens
- Input IDs
- Attention Mask

**Result:** Successfully tokenized all three sentences.

### Task 2: Rare Word Sub-word Tokenization

Used the word:

`antidisestablishmentarianism`

The tokenizer divided the word into eight sub-word pieces:

```text
['anti', '##dis', '##est', '##ab',
 '##lish', '##ment', '##arian', '##ism']
```

**Result:** Successfully demonstrated sub-word tokenization.

### Task 3: Sentiment Analysis Pipeline

Used:

`pipeline('sentiment-analysis')`

Tested five sample sentences.

| Sentence | Predicted Label | Score |
|---|---|---:|
| I really enjoyed this machine learning course. | POSITIVE | 0.9999 |
| The customer service was very helpful. | POSITIVE | 0.9994 |
| This product is terrible and disappointing. | NEGATIVE | 0.9998 |
| I am unhappy with the support I received. | NEGATIVE | 0.9995 |
| The application works perfectly and saves my time. | POSITIVE | 0.9995 |

**Result:** Successfully performed sentiment analysis on all five sentences.

### Task 4: Named Entity Recognition (NER)

Used:

`pipeline('ner', aggregation_strategy='simple')`

Input sentence:

```text
Ravi from Yoho Technologies paid Rs. 45000
in Chennai on 12 March
```

Extracted entities:

| Entity | Entity Type |
|---|---|
| Ravi | PER |
| Yoho Technologies | ORG |
| Chennai | LOC |

**Result:** Successfully identified three named entities.

Note: The pretrained NER model did not extract the payment amount (Rs. 45000) or date (12 March).

### Task 5: Zero-Shot Classification

Used:

`pipeline('zero-shot-classification')`

Customer support ticket:

```text
My subscription payment was charged twice.
I want a refund for the duplicate payment.
```

Candidate categories:

- Billing
- Technical
- Account

Classification results:

| Category | Score |
|---|---:|
| Account | 0.6222 |
| Billing | 0.2156 |
| Technical | 0.1622 |

**Predicted Category: Account**

Result: Successfully classified the support ticket into one of the three candidate categories.

Note: The model predicted Account even though the ticket describes a billing-related issue. This is the actual model output.

## 4. Project Structure

```text
Week3_Day4_Task1_Tokenisers_Pipelines/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── outputs/
    ├── task1_output.txt
    └── .gitkeep
```

## 5. Installation

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

## 6. How to Run

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Execute the Python program:

```powershell
python main.py
```

Save the execution output:

```powershell
python main.py 2>&1 | Tee-Object -FilePath outputs\task1_output.txt
```

Note: Pretrained models are downloaded automatically during the first execution. An internet connection is required for the initial download.

## 7. Concepts Learned

1. AutoTokenizer and pretrained tokenizers.
2. Tokens, input IDs and attention masks.
3. WordPiece sub-word tokenization.
4. Sentiment analysis using Transformers pipelines.
5. Named Entity Recognition (NER).
6. Zero-shot text classification.

## 8. Submission

The project includes:

- Python source code (`main.py`)
- Dependencies (`requirements.txt`)
- Execution output (`outputs/task1_output.txt`)
- Project documentation (`README.md`)

**Status:** All five programming activities were implemented and executed successfully.

---

**Project:** Tokenisers and Pipelines  
**Week:** 3  
**Day:** 4  
**Task:** 1