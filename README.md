# IPL Match Prediction Using Machine Learning

This repository contains a clean, GitHub-ready version of an IPL match prediction project based on ball-by-ball and match-level data. It predicts the probability of the chasing team winning in the second innings using machine learning.

## Project Highlights
- End-to-end preprocessing pipeline
- Feature engineering for live chase context
- Logistic Regression and Random Forest options
- Model training + saved pipeline
- Match progression probability chart
- GitHub-friendly structure for resume use

## Folder Structure
```text
IPL-Match-Prediction-System/
│
├── data/
│   ├── raw/
│   │   ├── matches.csv
│   │   └── deliveries.csv
│   └── README.md
│
├── notebooks/
│   └── ipl_match_prediction_starter.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict_match.py
│   └── match_progression.py
│
├── models/
│   └── .gitkeep
│
├── outputs/
│   └── .gitkeep
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset
This project expects two CSV files:
- `matches.csv`
- `deliveries.csv`

Place both files inside:

```bash
data/raw/
```

If you do not have the original dataset used in the report, you can use a public IPL dataset with the same schema or adapt column names accordingly.

## Features Used
The model uses:
- batting_team
- bowling_team
- city
- runs_left
- balls_left
- wickets_left
- target_runs
- current run rate (`crr`)
- required run rate (`rrr`)

## Model Options
You can train either:
- Logistic Regression
- Random Forest

## Setup

### 1. Create a virtual environment
```bash
python -m venv .venv
```

### 2. Activate it
**Mac / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install packages
```bash
pip install -r requirements.txt
```

## Train the Model
From the project root, run:

```bash
python src/train.py --model logistic
```

This will:
- read the CSV files
- build the training dataset
- train the pipeline
- save the trained model to `models/pipe.pkl`
- save metrics to `outputs/metrics.json`

## Make a Single Prediction
Example:

```bash
python src/predict_match.py \
  --batting-team "Mumbai Indians" \
  --bowling-team "Chennai Super Kings" \
  --city "Mumbai" \
  --runs-left 45 \
  --balls-left 30 \
  --wickets-left 6 \
  --target-runs 180 \
  --crr 8.50 \
  --rrr 9.00
```

## Generate Match Progression Chart
Example:

```bash
python src/match_progression.py --match-id 335
```

This saves:
- `outputs/match_progression.csv`
- `outputs/match_progression.png`

## Suggested Resume Description
Built an IPL match prediction system using machine learning on ball-by-ball cricket data, engineered live chase-state features such as runs left, balls left, wickets left, current run rate, and required run rate, and developed Logistic Regression / Random Forest pipelines to estimate dynamic win probabilities during the second innings.

## Notes
- This repo is structured for reproducibility and presentation.
- If your dataset uses different team names or columns, adapt the mappings in `src/preprocess.py`.
- For a stronger GitHub project, add:
  - one screenshot of the progression chart
  - one screenshot of model accuracy output
  - a short “Results” section after you run the project