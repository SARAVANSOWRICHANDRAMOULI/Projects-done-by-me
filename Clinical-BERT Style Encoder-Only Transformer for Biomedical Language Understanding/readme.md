# Clinical-BERT Style Encoder-Only Transformer for Biomedical Language Understanding

### M.Tech Group Academic Project

An implementation of a compact BERT-style encoder-only Transformer built from scratch using PyTorch and trained on the MedQuAD biomedical corpus through Masked Language Modeling (MLM).

---

## 1. Project Overview

This project was developed as a **group academic project during our Master of Technology (M.Tech) programme**.

The primary objective was to design and implement a Clinical-BERT-style encoder-only Transformer architecture for biomedical language understanding.

Instead of relying on an existing pretrained BERT model, this project focuses on implementing its fundamental components from scratch, including custom tokenization, embedding layers, multi-head self-attention, Transformer encoder blocks, and Masked Language Modeling.

The model is trained using medical text extracted from the MedQuAD dataset to learn contextual representations of biomedical terminology.

## 2. Project Objectives

- Develop a biomedical text preprocessing pipeline.
- Train a custom Byte Pair Encoding (BPE) tokenizer.
- Implement Masked Language Modeling (MLM).
- Design token, positional, and segment embeddings.
- Implement multi-head self-attention from scratch.
- Build a six-layer Transformer encoder.
- Train the model using the MedQuAD dataset.
- Evaluate model performance using loss, perplexity, and masked-token prediction accuracy.

## 3. Academic Project Information

| Category | Details |
|---|---|
| Programme | Master of Technology (M.Tech) |
| Project Type | Group Academic Project |
| Domain | Artificial Intelligence and Natural Language Processing |
| Subdomain | Biomedical NLP |
| Architecture | Encoder-Only Transformer |
| Learning Objective | Masked Language Modeling |
| Framework | PyTorch |
| Development Environment | Google Colab |

### Group Members

| S.No. | Name | BITS ID |
|---|---|---|
| 1 | AJAY D | 2024AD05118 |
| 2 | NILADRI TANAY PRUSTY | 2024AC05429 |
| 3 | CHANDRAMOULI SARAVAN SOWRI | 2024AD05098 |
| 4 | SANDEEP K ACHARYA | 2024AD05086 |

**Contribution:** The assignment document records 100% contribution for each group member.

## 4. Dataset

**Dataset:** MedQuAD (Medical Question Answering Dataset)

MedQuAD provides biomedical question-and-answer content collected from medical information sources.

The project uses medical answer text to construct a sentence-level corpus for language-model pretraining.

### Dataset Preprocessing

The preprocessing pipeline includes:

1. Extracting medical answer text.
2. Removing HTML tags and structural noise.
3. Removing repetitive boilerplate content.
4. Converting text to lowercase.
5. Performing sentence segmentation.
6. Filtering sentences based on length.
7. Splitting the corpus into training, validation, and testing datasets.

### Dataset Distribution

| Dataset | Number of Sentences |
|---|---:|
| Training | 125,823 |
| Validation | 15,727 |
| Testing | 15,729 |
| **Total** | **157,279** |

The dataset was divided using an 80:10:10 split.

## 5. Model Architecture

The project implements a compact BERT-style encoder-only Transformer.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Vocabulary Size | 16,000 |
| Hidden Dimension | 256 |
| Transformer Layers | 6 |
| Attention Heads | 8 |
| Feed-Forward Dimension | 1,024 |
| Maximum Sequence Length | 128 |
| Dropout | 0.1 |
| Batch Size | 32 |

### Major Components

**1. Custom BPE Tokenizer**

A domain-specific Byte Pair Encoding tokenizer is developed to represent biomedical terminology using subword tokens.

Special tokens:
- `[PAD]`
- `[UNK]`
- `[CLS]`
- `[SEP]`
- `[MASK]`

**2. MLM Data Collator**

Implements masked language modelling by selecting tokens for prediction and constructing corresponding training labels.

**3. Embedding Layers**

Combines:
- Token embeddings
- Positional embeddings
- Segment embeddings

**4. Multi-Head Self-Attention**

Implements query, key, and value projections and scaled dot-product attention.

**5. Transformer Encoder**

Implements six encoder layers containing:
- Multi-head self-attention
- Feed-forward neural networks
- Residual connections
- Layer normalization
- Dropout

**6. MLM Prediction Head**

Predicts vocabulary tokens at masked positions during training.

The attention and encoder components are implemented using PyTorch operations rather than directly using built-in Transformer encoder modules.

## 6. Training Configuration

| Parameter | Value |
|---|---|
| Training Objective | Masked Language Modeling |
| Optimizer | AdamW |
| Learning Rate | 0.0002 |
| Weight Decay | 0.01 |
| Epochs | 20 |
| Batch Size | 32 |
| Random Seed | 42 |
| Learning Rate Scheduler | Warmup + Cosine Decay |

## 7. Experimental Results

The following results are transcribed from the recorded notebook outputs.

### Training and Validation

| Metric | Result |
|---|---:|
| Initial Training Loss | 6.5981 |
| Final Training Loss | 2.1702 |
| Final Validation Loss | 2.1231 |
| Validation Perplexity | 8.36 |

### Test Evaluation

| Metric | Result |
|---|---:|
| Test MLM Loss | 2.1209 |
| Test Perplexity | 8.34 |
| Top-1 Accuracy | 60% |
| Top-5 Accuracy | 80% |

**Evaluation Note:** The recorded test accuracy was calculated using five test sentences and ten masked positions. These preliminary results should not be interpreted as evidence of robust generalization.

## 8. Technology Stack

- Python
- PyTorch
- Hugging Face Datasets
- Hugging Face Tokenizers
- NLTK
- NumPy
- Matplotlib
- Google Colab

## 9. Repository Structure

```text
Clinical-BERT-Biomedical-NLP/
│
├── Assignment_1_SPS_PS1_Group_129.ipynb
│
├── Assignment_1_SPS_PS1_Group_129.pdf
│
├── clean_medical_corpus_train.txt
│
├── clean_medical_corpus_val.txt
│
├── clean_medical_corpus_test.txt
│
├── tokenizer.json
│
└── README.md
```

## 10. Implementation Workflow

```text
MedQuAD Dataset
       |
       v
Biomedical Text Preprocessing
       |
       v
Sentence-Level Corpus Generation
       |
       v
Custom BPE Tokenizer
       |
       v
MLM Data Collator
       |
       v
Token + Position + Segment Embeddings
       |
       v
Multi-Head Self-Attention
       |
       v
Six Transformer Encoder Layers
       |
       v
MLM Prediction Head
       |
       v
Model Training and Evaluation
```

## 11. How to Run the Project

1. Clone or download the project repository.
2. Open the Jupyter Notebook in Google Colab.
3. Configure the required Python libraries.
4. Ensure the MedQuAD dataset is accessible.
5. Execute the notebook cells sequentially.
6. Review preprocessing outputs and tokenizer generation.
7. Execute model architecture verification.
8. Run the MLM training process.
9. Evaluate the model using the held-out test corpus.

A GPU-enabled environment is recommended for faster training.

## 12. Future Enhancements

Potential improvements include:

- Increasing the test evaluation sample size.
- Improving the biomedical tokenizer vocabulary.
- Conducting experiments with different model dimensions.
- Evaluating additional masking strategies.
- Improving reproducibility and checkpoint management.
- Fine-tuning the pretrained encoder for downstream biomedical NLP tasks.
- Comparing the implementation against established pretrained language models.

## 13. Learning Outcomes

This M.Tech group project provided practical experience in:

- Biomedical Natural Language Processing.
- Self-supervised language-model training.
- Custom subword tokenization.
- Transformer architecture implementation.
- Attention mechanisms.
- Deep learning with PyTorch.
- Experimental evaluation and analysis.
- Collaborative academic software development.

## 14. Limitations and Disclaimer

This implementation is an academic prototype developed for learning and experimentation in biomedical language modelling.

It is not a clinically validated model and must not be used for diagnosis, treatment recommendations, or other medical decisions.

The reported experimental metrics are preliminary and require more extensive evaluation.

## 15. Acknowledgements

We acknowledge the contributors of the MedQuAD dataset and the open-source communities behind PyTorch, Hugging Face, NLTK, NumPy, and Matplotlib.

---

**Academic Programme:** Master of Technology (M.Tech)  
**Project Category:** Group Academic Project  
**Project Domain:** Biomedical Natural Language Processing  
**Project Title:** Clinical-BERT Style Encoder-Only Transformer for Biomedical Language Understanding