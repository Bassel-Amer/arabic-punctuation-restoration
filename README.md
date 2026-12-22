# Arabic Punctuation Restoration

Restoring punctuation in unpunctuated Arabic text with deep learning and Transformers. The task is framed as **sequence labeling**: for every word, the model predicts which punctuation mark, if any, follows it.

- **Data:** 6.68 million labeled words from SSAC-UNPC, with 7 classes
- **Deep learning models:** RNN, GRU, BiLSTM, BiLSTM with attention, and BiLSTM with focal loss
- **Transformers:** AraBERT v2 set up for token classification
- **Final model:** BiLSTM with frozen AraVec embeddings, reaching **0.949 weighted F1** and **0.95 accuracy** on validation

## Contents

- [Example](#example)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Transformers: AraBERT](#transformers-arabert)
- [Limitations](#limitations)
- [Running the notebook](#running-the-notebook)
- [Next steps](#next-steps)
- [References](#references)

## Example

The label of each word is the mark that comes after it:

| | | | | | |
|---|---|---|---|---|---|
| **Word** | اكل | الولد | الخبز | وشرب | الماء |
| **Label** | NO_PUNCT | NO_PUNCT | COMMA | NO_PUNCT | PERIOD |
| **ID** | 0 | 0 | 2 | 0 | 1 |

This corresponds to the sentence `أكل الولد الخبز، وشرب الماء.`

## Dataset

The data comes from **SSAC-UNPC**, the United Nations part of the [Arabic Punctuation Dataset](https://data.mendeley.com/datasets/2pkxckwgs3/2). It contains individual sentences in shuffled order. The data is not included in this repository. Check the dataset page for its licence and download.

Processing 300,000 sentences gives 6,678,219 labeled words:

| ID | Class | Mark | Words | Share |
|---|---|---|---:|---:|
| 0 | NO_PUNCT | none | 6,062,248 | 90.78% |
| 1 | PERIOD | . | 298,835 | 4.47% |
| 2 | COMMA | ، | 293,198 | 4.39% |
| 3 | QUESTION | ؟ | 1,515 | 0.02% |
| 4 | EXCLAMATION | ! | 35 | <0.01% |
| 5 | SEMICOLON | ؛ | 13,636 | 0.20% |
| 6 | COLON | : | 8,752 | 0.13% |

**Class imbalance.** About 91% of the words have no punctuation. To reduce this, `NO_PUNCT` was undersampled and the minority classes were oversampled. The architectures were first compared on a smaller subset (15,800 sentences), and the final models were then trained on resampled data.

## Method

**1. Normalization.** Unify letter variants (أ, إ, آ become ا, and ى becomes ي), remove diacritics and tatweel, convert Arabic-Indic digits, and map Latin punctuation to its Arabic equivalent.

**2. Label alignment.** Separate the marks from the words, then turn each mark into the label of the word before it. The marks are removed from the input.

**3. Encoding.** Build the vocabulary from the training split only, and pad sequences to 128 words. Padded positions get the label `-100`.

**4. Masked training.** The loss, accuracy and F1 all ignore padded positions. Training uses Adam (learning rate 1e-4, gradient clipping), early stopping, learning-rate reduction, and checkpoints selected by validation weighted F1.

**5. Final model.**

```
Input (128 word IDs)
  → AraVec embedding, 300-d, Wikipedia CBOW, frozen
  → Bidirectional LSTM, 128 units per direction
  → Dense + softmax over 7 classes, for every word
```

## Results

All scores are on **validation** data. Because most words have no punctuation, accuracy and weighted F1 look high even for a weak model, so the architectures are also compared by **macro F1**, which treats every class equally.

### Comparing architectures (subset)

| Model | Embeddings | Batch | Accuracy | Weighted F1 | Macro F1 | Comma F1 | Period F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| *Always NO_PUNCT* | – | – | *0.91* | *0.865* | *0.16* | *0.00* | *0.00* |
| RNN | random | 64 | 0.90 | 0.884 | 0.23 | 0.25 | 0.21 |
| RNN | AraVec, frozen | 64 | 0.91 | 0.873 | 0.19 | 0.16 | 0.02 |
| GRU | AraVec, frozen | 128 | 0.91 | 0.875 | 0.20 | 0.17 | 0.06 |
| BiLSTM | random | 128 | 0.94 | 0.934 | 0.36 | 0.34 | 0.87 |
| BiLSTM + attention | AraVec, frozen | 128 | 0.95 | 0.941 | 0.37 | 0.28 | 0.97 |
| BiLSTM | AraVec, trainable | 128 | 0.95 | 0.943 | 0.38 | **0.44** | 0.90 |
| BiLSTM | AraVec, frozen | 128 | 0.95 | 0.943 | 0.38 | 0.42 | 0.91 |
| **BiLSTM** | **AraVec, frozen** | **64** | **0.96** | **0.950** | **0.40** | 0.43 | **0.98** |

<sub>Macro F1 is averaged over the six classes present in this validation set. For the RNN and GRU rows, the notebook prints lower values (0.20, 0.17 and 0.17) because it also counts EXCLAMATION, which has no examples there.</sub>

- **Reading in both directions matters most.** Moving from one-directional models to a BiLSTM gives the largest gain, since a mark often depends on the words that follow it.
- **Attention and trainable embeddings did not improve the overall scores** at this data size.

### Final models (resampled data)

| Model | Epochs | Accuracy | Weighted F1 |
|---|---:|---:|---:|
| BiLSTM + weighted focal loss | 10 | 0.79 | 0.831 |
| BiLSTM | 10 | 0.95 | 0.943 |
| **BiLSTM** | **15** | **0.95** | **0.949** |

Per-class scores for the final model:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| NO_PUNCT | 0.96 | 0.99 | 0.98 |
| PERIOD | 0.99 | 0.99 | 0.99 |
| QUESTION | 0.92 | 0.88 | 0.90 |
| COLON | 0.90 | 0.68 | 0.77 |
| SEMICOLON | 0.74 | 0.62 | 0.68 |
| COMMA | 0.71 | 0.46 | 0.55 |
| EXCLAMATION | 1.00 | 0.34 | 0.50 |

Commas are the hardest common mark: the model finds fewer than half of them.

![Training and validation curves for the final model](assets/training_curves.png)

## Transformers: AraBERT

The project also uses the pre-trained Transformer **AraBERT v2** (`aubmindlab/bert-base-arabertv2`) for token classification:

- **Preprocessing:** AraBERT's own word segmentation (for example, `وتعرب` becomes `و+ تعرب`)
- **Label alignment:** each label is placed on the first sub-token of its word, and the other sub-tokens are ignored
- **Long sentences:** split into overlapping windows, with each word labeled only once
- **Training:** focal loss and accuracy that both ignore masked positions, with mixed precision and a data generator for the larger run

The label alignment was corrected after the last training run, so no AraBERT scores are reported here.

## Limitations

- **The final scores may be optimistic.** The resampled data was split into training and validation sets after oversampling, so copies of a sentence may appear in both. There is no separate test set.
- **The model works on one sentence at a time.** Nearly every sentence in the data ends with a period, which makes periods easy to predict. Continuous text with several sentences has not been tested.
- **The data covers one domain.** UN documents are formal Modern Standard Arabic, so results on informal text may be weaker.

## Running the notebook

The experiments ran on Google Colab with a T4 GPU and Python 3.12. The saved outputs can be read directly on GitHub.

```bash
pip install tensorflow tf-keras "transformers<5" arabert farasapy gensim scikit-learn pandas matplotlib seaborn
```

1. Download SSAC-UNPC and set `DATASET_PATH`.
2. Download the AraVec Wikipedia CBOW 300-d model and set `PRETRAINED_EMBEDDING_PATH`.
3. Change the Google Drive paths for the CSV files and checkpoints to your own.
4. Run one part at a time. Farasa, used by AraBERT, also needs Java.

**The notebook is a record of the experiments and does not run from start to finish as it is:**

- The resampling code was run separately and is not included, so `oversampled_balanced_data.csv` has to be recreated.
- `evaluate_model_on_texts`, used for the example sentence, is not defined in the notebook.
- The regex meant to remove non-Arabic characters has no effect and needs correcting.
- Trained weights are not included, and some checkpoint file names come from earlier runs.

```
├── arabic_punctuation_restoration.ipynb   # data processing, training and evaluation
├── assets/                                # figure used in this README
└── README.md
```

## Next steps

- Split the data before resampling and report scores on a separate test set
- Retrain AraBERT with the corrected label alignment
- Train on passages with several sentences
- Add a small inference script that takes raw text and returns punctuated text

## References

- S. Yagi, A. Elnagar and E. Yaghi, [Arabic punctuation dataset](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10859254/), *Data in Brief*, 2024. [Data on Mendeley](https://data.mendeley.com/datasets/2pkxckwgs3/2)
- A. B. Soliman, K. Eisa and S. R. El-Beltagy, [AraVec: A set of Arabic Word Embedding Models for use in Arabic NLP](https://github.com/bakrianoo/aravec), ACLing 2017
- W. Antoun, F. Baly and H. Hajj, AraBERT: Transformer-based Model for Arabic Language Understanding, OSACT 2020. [Model](https://huggingface.co/aubmindlab/bert-base-arabertv2)
