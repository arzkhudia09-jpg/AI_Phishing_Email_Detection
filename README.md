# AI-Based Phishing Email Detection

An AI and Natural Language Processing (NLP) project developed during the **IICT 45-Day Summer Internship**. The project analyzes email text, identifies suspicious language patterns, and classifies each message as **phishing (1)** or **legitimate (0)**.

## Project Overview

Phishing emails attempt to steal sensitive information, credentials, financial details, or personal data by pretending to come from a trusted source. This project compares four machine learning models trained on email text and selects the strongest approach using accuracy, precision, recall, and F1-score.

The implemented models are:

- Logistic Regression
- Multinomial Naive Bayes
- Random Forest
- Neural Network (MLPClassifier)

## Intern Details

- **Program:** IICT 45-Day Summer Internship
- **Project Type:** Machine Learning / NLP
- **Domain:** Cybersecurity
- **Task:** Binary email classification
- **Developer:** *Add intern name*

## Dataset

The project uses a combined email text dataset with the following columns:

| Column | Description |
|---|---|
| `text_combined` | Complete email text used for analysis |
| `label` | Target class: `1` for phishing and `0` for legitimate |

The original dataset contained 82,486 email records. Before training, the project filters messages shorter than 20 characters or longer than 40,000 characters. According to the project analysis, 82,362 records remained after filtering.

Place the dataset at:

```text
dataset/raw_dataset/phishing_email.csv
```

The dataset is not included in every clone of this repository. Add the CSV file to the location above before running the project.

## Methodology

### 1. Data Loading

The dataset is loaded with Pandas. Email length is calculated and abnormal-length records are removed.

### 2. Text Cleaning

The cleaned text pipeline:

- Converts text to lowercase
- Removes URLs
- Removes HTML tags
- Removes numbers and special characters
- Removes extra whitespace
- Removes English stopwords

### 3. Feature Extraction

Cleaned email text is converted into numerical features using **TF-IDF** (`TfidfVectorizer`) with a maximum of 5,000 features.

### 4. Train-Test Split

The data is split into:

- 80% training data
- 20% testing data

A fixed `random_state=42` and stratified splitting are used to ensure reproducible results.

### 5. Model Training and Evaluation

The project trains four models and measures:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Model Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 98.22% | 98.06% | 98.53% | 98.29% |
| Naive Bayes | 96.14% | 97.82% | 94.69% | 96.23% |
| **Random Forest** | **98.34%** | **98.57%** | **98.23%** | **98.40%** |
| Neural Network | 97.69% | 97.92% | 97.64% | 97.78% |

**Random Forest achieved the highest accuracy and F1-score. Logistic Regression achieved the highest recall**, which is useful when the goal is to minimize missed phishing emails.

## Confusion Matrix

The Random Forest confusion matrix shows:

- 7,780 legitimate emails correctly classified
- 8,419 phishing emails correctly classified
- 122 legitimate emails classified as phishing
- 152 phishing emails classified as legitimate

![Random Forest Confusion Matrix](output/random_forest_confusion_matrix.png)

## Feature Importance

Random Forest identifies words that contribute most to classification decisions. The project exports the complete importance table and visualizes the top 20 features.

![Top 20 Random Forest Features](output/rf_top20_features.png)

## Sample Visualizations

### Class Distribution

![Phishing vs Legitimate Emails](images/phishing_vs_legimate_email_distribution.png)

### Email Length Distribution

![Email Length Distribution](images/email_length_distribution_after.png)

## Project Structure

```text
AI_Phishing_Email_Detection/
|-- main.py                  # Modular workflow entry point
|-- functions.py             # Loading, cleaning, modeling, and plotting functions
|-- raw_main.py              # Complete executable training and evaluation script
|-- rewuirements.txt         # Project dependencies file
|-- dataset/
|   |-- raw_dataset/
|   |   `-- phishing_email.csv
|   `-- cleaned_dataset/
|       `-- cleaned_df.csv
|-- images/
|   `-- Dataset distribution and email-length plots
|-- output/
|   |-- model_comparisn.csv
|   |-- rf_feature_importance.csv
|   |-- rf_top20_features.png
|   `-- *_confusion_matrix.png
|-- report/
|   |-- IEEE_Report.pdf
|   `-- notes.txt
`-- Project Details/
    `-- project_work_2.pdf
```

## Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow scripts for the current session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 2. Install dependencies

```powershell
pip install pandas numpy seaborn matplotlib nltk scikit-learn
```

The first run also requires the NLTK English stopword list:

```python
import nltk
nltk.download("stopwords")
```

### 3. Prepare directories

Create the required dataset and output folders if they do not already exist:

```powershell
New-Item -ItemType Directory -Force dataset\raw_dataset,dataset\cleaned_dataset,images,output
```

Place `phishing_email.csv` in `dataset\raw_dataset`.

## Usage

From the project root, run the complete training script:

```powershell
python raw_main.py
```

This script cleans the data, creates TF-IDF features, trains all four models, and generates comparison and visualization outputs.

You can also use the modular functions in `functions.py` from `main.py`.

## Generated Outputs

Running the project creates or updates:

- `dataset/cleaned_dataset/cleaned_df.csv`
- `output/model_comparisn.csv`
- `output/rf_feature_importance.csv`
- `output/rf_top20_features.png`
- Confusion matrices for all four models
- Dataset distribution and email-length charts

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn

## Limitations

- The system performs static text-based classification and does not inspect live network links or attachments.
- Accuracy may vary when processing messages that differ from the training dataset.
- Some important features may reflect patterns or vocabulary specific to the source dataset.
- The saved results are evaluation results and do not include a deployed web or email-client interface.

## Conclusion

The project demonstrates that machine learning and NLP can effectively detect phishing email text. After cleaning and TF-IDF vectorization, Random Forest provided the best overall performance for this dataset, while Logistic Regression provided the highest recall.

## Report

The detailed internship report is available in [report/IEEE_Report.pdf](report/IEEE_Report.pdf).
