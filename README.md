Sequence Labeling for Language ID in Hindi-English Code-Mix

This project implements multiple approaches for token-level language identification (LID) in Hindi–English code-mixed text. The notebook includes data preparation, tokenization, and modeling using sequence models (LSTM encoder-decoder), conditional random fields (CRF), classical ML (SVM), and transformer-based methods (BERT). The main goal is to classify each token in a code-mixed sentence as Hindi, English, or other.

Project Overview

High-level workflow:
- Data loading and cleaning: parse CSV of token sequences and labels.
- Tokenization: build tokenizers for input tokens and label tokens.
- Sequence padding: pad token sequences to fixed lengths.
- Model experiments:
  - LSTM encoder-decoder for sequence-to-sequence token tagging.
  - CRF with handcrafted features for sequence labeling.
  - SVM with TF-IDF features for token classification.
  - BERT fine-tuning for token/sequence classification via flattened tokens.
- Evaluation: token-level accuracy and classification reports.

Project Steps

1. Data Preparation
   - Load CSV containing tokenized sentences and corresponding token-level language labels.
   - Clean bracket and quote characters and split strings to build lists of tokens and labels.

2. Tokenization and Padding
   - Fit a Keras Tokenizer on input token lists and on label lists.
   - Convert tokens/labels to integer sequences and pad to uniform length.

3. LSTM Encoder-Decoder (Sequence-to-Sequence)
   - Build an embedding layer (mask_zero=True) followed by an encoder LSTM, RepeatVector, and decoder LSTM with TimeDistributed dense + softmax to predict label indices per timestep.

4. CRF
   - Extract handcrafted features per token (is_first, is_last, prefix/suffix, prev/next token, casing, digit flags).
   - Train a sklearn-crfsuite CRF model on feature sequences and token labels.

5. SVM (Baseline)
   - Flatten tokens and labels and use TF-IDF for token feature vectors.
   - Train an SVM classifier on token-level TF-IDF features as a baseline.

6. BERT
   - Flatten token sequences to train/fine-tune a BERT-based classifier for token labels.
   - Use Hugging Face Trainer for fine-tuning and evaluation.

Model Architectures (High-level)

LSTM Encoder-Decoder
- Embedding layer → Encoder LSTM → RepeatVector → Decoder LSTM (return_sequences=True) → TimeDistributed Dense with softmax for per-token classification.

CRF
- Feature-based tagger using token-level features and global sequence modeling (transition scores between labels).

SVM
- Classical token-level classifier using TF-IDF features and linear SVM.

BERT
- Transformer-based contextual encoder applied to tokens; classifier head for token labels (or flattened token approach for simplicity).

Simplified Math (Intuition)

- Embedding: map each token index i to vector v_i.
- LSTM: maintains hidden state h_t that summarizes past tokens; uses gates to update h_t based on input and previous state.
- Softmax for token prediction: probability over labels p = softmax(W h_t + b).
- CRF: models sequence label probability with emission scores (from features) and transition scores between neighboring labels; inference uses Viterbi to find best tag sequence.
- BERT self-attention: compute attention weights via dot-product of queries and keys, produce context-aware representations via weighted sums of values.

Evaluation
- Token-level accuracy and classification reports (precision, recall, F1) are used.
- For CRF and sequence models, evaluate on held-out test split at token level.

Usage

Prerequisites
- Python 3.8+
- Install dependencies (see next section).

Quick run (PowerShell)
- Open PowerShell and navigate to project folder:
  cd "d:\ML projects  Github\Multilingual-Language-Identification-in-Code-Mixed-Text--main\Multilingual-Language-Identification-in-Code-Mixed-Text--main"
- Run notebook in Jupyter or execute cells in order.

Notes
- Update file paths to datasets if not using Kaggle environment.
- For BERT training, ensure GPU availability or reduce batch size / sequence length.

Dependencies
- numpy, pandas
- tensorflow (or tensorflow-cpu)
- scikit-learn
- sklearn-crfsuite
- transformers, torch
- tqdm (optional)

Data
- Example uses a dataset CSV named `lid_hineng_train.csv` with columns for token sequences and token-level labels. Adapt paths as needed.

License
- MIT License (adjust as needed)