# Music Genre Classification

Classifies music clips into 10 genres from audio features, using two neural networks built in TensorFlow: an MLP and a CRNN (1D convolutions followed by bidirectional LSTMs).

## Data

[GTZAN](https://www.tensorflow.org/datasets/catalog/gtzan): 10 genres with 100 tracks each, 30 seconds per track. One jazz file could not be read, so 999 tracks were used. The audio is not included in this repository.

## Pipeline

1. **Exploration:** waveforms, spectrograms, and feature comparisons across genres.
2. **Audio cleaning:** noise reduction, volume normalization, and splitting into 3-second segments (9,968 in total).
3. **Features:** MFCCs, chroma, spectral, energy, and tempo features, reduced to the top 15 with a random forest.
4. **Augmentation:** time stretching and pitch shifting, which add 2,000 segments.
5. **Training:** MLP and CRNN with early stopping and learning rate scheduling.

## Results

| Model | Test accuracy (3-second segments) |
|---|---|
| MLP | 62.6% |
| CRNN | 61.0% |

Random guessing would score about 10%.

**Known limitation:** segments were split at random, so segments from the same track can appear in both the training and test sets. These scores are therefore likely higher than they would be on completely new songs. Splitting by track is the next step.

## Running it

The notebook was written for Google Colab. Download GTZAN, place it in your Google Drive, and set `base_dir` in the data loading cell to your `genres_original` folder.
