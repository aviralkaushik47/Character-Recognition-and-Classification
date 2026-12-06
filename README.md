# Character Recognition and Classification

A two-stage machine learning project investigating how handcrafted image features can be used to distinguish letters from other symbols and classify individual character categories.

## Overview

This project combines image preprocessing, feature engineering, statistical analysis and supervised learning. The first stage converts small grayscale character images into binary matrices, extracts numerical characteristics and explores relationships between those features. The second stage evaluates classifiers using holdout testing, stratified cross-validation and hyperparameter experiments.

The project was developed for a university data analytics and machine learning module. It is presented as a reproducible experimental workflow rather than a production OCR application.

## Technology stack

- Python and Jupyter Notebook
- NumPy, pandas and SciPy
- scikit-learn and statsmodels
- Matplotlib and seaborn
- PGM images and CSV datasets

## Workflow

```mermaid
flowchart TD
    A[PGM character images] --> B[18 by 18 binary matrices]
    B --> C[Handcrafted feature extraction]
    C --> D[Statistical analysis]
    C --> E[Classification datasets]
    D --> F[Regression experiments]
    E --> G[Logistic regression]
    E --> H[K-nearest neighbours]
    E --> I[Random forest]
    G --> J[Model evaluation]
    H --> J
    I --> J
```

## Stage 1 — Image preprocessing and feature analysis

1. Read 140 PGM images representing letters a–j and three non-letter symbol categories (sad face, smiley face and exclamation mark).
2. Threshold grayscale values into binary 18 × 18 matrices and store them in CSV format.
3. Extract geometric and structural features, including foreground pixel count, occupied rows and columns, aspect ratio, neighbourhood statistics, connected regions, enclosed areas and the proportion of foreground pixels on the left side.
4. Compare distributions using descriptive statistics, histograms, t-tests, Pearson correlations and heatmaps.
5. Explore linear regression with recursive feature elimination and logistic regression for letter/non-letter classification.

The feature dataset contains 140 observations. The recorded linear regression experiment achieved a held-out R² of 0.9449 when predicting aspect ratio. This illustrates a relationship between engineered features; it is not a classification accuracy result.

## Stage 2 — Supervised classification

| Approach | Task | Evaluation |
| --- | --- | --- |
| Logistic regression | Letter versus non-letter classification using pixel count and aspect ratio | Stratified 80/20 holdout, 5-fold stratified cross-validation, confusion matrices and ROC/AUC |
| K-nearest neighbours | Classify five selected categories: a, j, smiley, sad and exclamation mark | Compare odd k values from 1 to 13; training accuracy and 5-fold stratified cross-validation |
| Random forest | Multiclass classification on the wider combined feature dataset | 5-fold stratified cross-validation across tree counts and predictors per split; stability assessment across 15 random seeds |

### Recorded notebook results

| Experiment | Result |
| --- | ---: |
| Binary logistic regression — holdout accuracy | 57% |
| Binary logistic regression — cross-validated accuracy | 62% |
| Binary logistic regression — cross-validated F1 score | 0.69 |
| KNN — highest mean cross-validated accuracy in sweep (k=3) | 75.08% |
| Random forest — best cross-validated configuration (375 trees, 6 predictors per split) | 80.15% |
| Random forest — mean accuracy over 15 seeds | 79.37% |

Results are extracted from the original saved notebook outputs. The KNN confusion-matrix cell independently uses k=1, so it should not be interpreted as the confusion matrix for the best cross-validation configuration. The random forest experiments used the wider combined feature dataset, so their results are not a direct comparison to the binary or five-category experiments. Repeated cross-validation on the same dataset is an internal evaluation, not independent external validation.

## Repository layout

Keep the two stages in separate directories because their notebook filenames overlap:

```text
Character-Recognition-and-Classification/
├── A1/
│   ├── pgms/                   # Original grayscale images
│   ├── images/                 # Binary pixel matrices
│   ├── features.csv          # Extracted feature dataset
│   ├── section1_code.ipynb     # Image conversion
│   ├── section2_code.ipynb     # Feature extraction
│   ├── section3_code.ipynb     # Exploratory statistical analysis
│   └── section4_code.ipynb     # Regression experiments
├── A2/
│   ├── features.csv          # Feature inputs
│   ├── section1_code.ipynb     # Logistic regression
│   ├── section2_code.ipynb     # KNN experiments
│   └── section3_code.ipynb     # Random forest experiments
└── README.md
```

## Getting started

Create a Python environment and install the dependencies:

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS/Linux: source .venv/bin/activate
python -m pip install jupyter numpy pandas scipy scikit-learn statsmodels matplotlib seaborn
jupyter notebook
```

Open the notebooks in each stage and run the sections in numeric order, with the notebook working directory set to the containing A1 or A2 folder. The portable copy uses relative paths, anonymised sample filenames and a consistent feature-column name. A1 reads PGM files from `pgms/` and regenerates matrices in `images/` and `features.csv`. Both stages include the same original feature dataset, which can be used without regenerating it. The preprocessing and extraction ran successfully after the portability edits and produced 140 rows with matching column names, and matching numerical feature values within floating-point tolerance. The original feature CSVs are retained for reproducing the historical experiments.

The random forest section references a tab-separated `A2/all_features.csv` file which was not included in the supplied archive. Obtain an authorised copy of that dataset before rerunning the section. The saved outputs remain historical evidence, not a guarantee that this section can currently be rerun. The notebooks retain the original experimental logic and recorded outputs; portability and anonymisation changes do not constitute a new model evaluation.

## Engineering and analytical skills

- Converting image data into structured numerical representations.
- Designing interpretable features and comparing feature distributions.
- Applying regression and classification with Python.
- Assessing overfitting by contrasting training and cross-validation performance.
- Investigating hyperparameter effects, model stability and reproducibility.
- Communicating results with confusion matrices, visualisations and statistical measures.

## Future improvements

- Parameterise dataset paths and package preprocessing as reusable functions.
- Use consistent feature schemas across all experiments.
- Evaluate preprocessing and feature scaling within cross-validation pipelines.
- Add reproducible dependency versions and automated tests.
- Validate models on an independent, authorised test dataset.

**Project context:** Academic machine learning project; datasets and results are for educational experimentation. Only publish source code, images and datasets for which sharing permission has been obtained.
