Overview

This project solves a binary sentiment classification task using the IMDB dataset.
Given a movie review, the model predicts:

1 = Positive

0 = Negative

The project focuses on:

text-specific EDA

thoughtful preprocessing

comparing multiple deep learning architectures

interpreting training dynamics and overfitting

Files

IMDB_Sentiment_Deep_Learning_Project.ipynb

IMDB_Sentiment_Project_Summary_Styled.pptx

Dataset

Loaded via tf.keras.datasets.imdb

50,000 reviews total

25,000 training

25,000 test

Methods Used

Three models were trained under a consistent setup:

Baseline_GAP

Embedding → GlobalAveragePooling → Dense

Text_CNN

Embedding → Conv1D → Pooling → Dense

BiLSTM

Embedding → Bidirectional LSTM → Dense

Shared configuration:

VOCAB_SIZE = 20000

MAX_LEN = 300

EMB_DIM = 128

EPOCHS = 5

EDA Summary

Review length distribution is right-skewed: most reviews are short, with a long tail of very long reviews.

Positive and negative reviews have similar length patterns.

These observations support using fixed sequence length padding/truncation for efficient model training.

Key Results (from this run)

Baseline_GAP achieved the best and most stable validation performance, peaking around 0.886.

Text_CNN reached high training accuracy quickly but showed clear overfitting after early epochs (best validation around 0.876).

BiLSTM showed moderate overfitting and validation fluctuations (best validation around 0.866).

Conclusions

Under the current training plan, the simplest model (Baseline_GAP) provided the strongest balance of performance and efficiency.
More complex models (CNN/LSTM) require stronger regularization and training controls to generalize reliably.

Future Improvements

Add EarlyStopping and ModelCheckpoint

Tune:

MAX_LEN (e.g., 200 / 300 / 400)

VOCAB_SIZE (e.g., 10k / 20k)

Try:

L2 regularization

lower learning rates

a lightweight Transformer baseline

How to Run

Recommended environment: Google Colab

Open the notebook.

Run all cells top-to-bottom.

Review the results table, training curves, and confusion matrices.

Dependencies:

Python 3.9+

TensorFlow 2.x

NumPy, Pandas, Matplotlib

scikit-learn
