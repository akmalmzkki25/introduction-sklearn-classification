# introduction-sklearn-classification

An introductory walkthrough of classification with scikit-learn, written as a single Jupyter notebook. Each section pairs short code cells with a written explanation (in Indonesian) of what the code does.

## Contents of the notebook

- Feature selection: variance threshold, and univariate selection with `SelectKBest` and the chi-squared test on the Iris dataset.
- Data preparation: shuffling the Iris data and splitting it into training and test sets.
- Classification models, each evaluated with accuracy, confusion matrix, precision, recall and F1:
  - decision tree (with a Graphviz visualisation and a depth-limited variant)
  - k-nearest neighbours (k = 3)
  - support vector machine (default RBF kernel)
  - logistic regression (class probabilities and coefficients)
- Linear regression on a toy dataset and on the scikit-learn diabetes dataset.
- Further evaluation: precision/recall/F1 reports, precision-recall and ROC curves on the breast cancer dataset, and k-fold cross-validation.
- Text classification on two 20 Newsgroups categories (`sci.space` and `rec.sport.baseball`) with TF-IDF features and logistic regression.
- Word embeddings for text classification with Gensim: Word2Vec (CBOW and skip-gram) trained on the corpus, pre-trained Word2Vec Google News and GloVe vectors, and Doc2Vec.

## Tech stack

- Python, Jupyter Notebook
- scikit-learn, NumPy, SciPy
- Gensim
- Matplotlib, seaborn, Graphviz

## Files

- `intro_sklearn.ipynb`: the notebook
- `iris`: Graphviz DOT export of the decision tree trained on the Iris data
- `.idea/`: PyCharm project settings

## Running it

Install the libraries listed above and run the notebook cells in order. The first cell installs `graphviz`, and the embedding section downloads the pre-trained Word2Vec and GloVe models through `gensim.downloader`, which needs an internet connection and a fair amount of disk space.
