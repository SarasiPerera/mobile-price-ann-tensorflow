# Mobile Price Classification with a Simple ANN

A small 2-hidden-layer artificial neural network built with TensorFlow/Keras that predicts whether a mobile phone belongs to the **high (1)** or **low (0)** price range based on its specifications (RAM, battery power, internal memory, etc.).

## Problem

A new mobile company wants to estimate the price range of its phones from their features. This project trains a simple ANN on historical phone data and saves the trained weights for future predictions.

## Dataset

- File: `data/Mobile_Price_Classification.csv`
- 2000 phones, 20 features, 1 target (`price_range`: 0 = low, 1 = high)
- No missing values, classes are balanced (1000 each)

## Model

| Layer | Neurons | Activation |
|---|---|---|
| Hidden 1 | 8 | ReLU |
| Hidden 2 | 4 | ReLU |
| Output | 1 | Sigmoid |

- Loss: binary crossentropy
- Optimizer: SGD
- Training: 100 epochs, batch size 32
- Split: 75% train / 25% test, features standardised with `StandardScaler`

## Results

Test accuracy: **0.6460**

The model identifies low-priced phones better (recall 0.71) than high-priced ones (recall 0.58). The notebook also includes the training curves, confusion matrix and classification report.

## Project structure

```
├── data/
│   └── Mobile_Price_Classification.csv
├── models/
│   └── mobile_price_ann.weights.h5
├── .gitignore
├── LICENSE
├── README.md
└── notebook.ipynb
```

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/SarasiPerera/mobile-price-ann-tensorflow.git
   cd mobile-price-ann-tensorflow
   ```
2. Install the dependencies:
   ```bash
   pip install tensorflow scikit-learn pandas matplotlib jupyter
   ```
3. Open `notebook.ipynb` in Jupyter (or VS Code / Google Colab) and run all cells.

The notebook reads the dataset directly from this repository, so an internet connection is needed.

## Using the saved weights

Rebuild the same architecture, then load the weights (see Section 12 of the notebook):

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([
    Dense(8, activation="relu", input_dim=20),
    Dense(4, activation="relu"),
    Dense(1, activation="sigmoid"),
])
model.load_weights("models/mobile_price_ann.weights.h5")
```

New data must be scaled with the same `StandardScaler` used in training.

## Tech stack

Python, TensorFlow/Keras, scikit-learn, pandas, matplotlib

## License

This project is licensed under the MIT License.
