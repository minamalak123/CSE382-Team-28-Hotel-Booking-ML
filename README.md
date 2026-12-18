# CSE382 Hotel Booking ML Project (Team 28)

End-to-end machine learning project on the City Hotel (H2) booking dataset.
Tasks: Regression (ADR), Classification (IsCanceled), Clustering.

## Team Members

| Name | Student ID | GitHub Username |
|------|------------|-----------------|
| Mina Malak Mounir Abdelmalek | 2400726 | minamalak123 |
| Abdelrahman Amro Hussein Mansour | 24P0350 | Abdelrahman0350 |
| Omar Ramy Mohamed Ahmed Salama | 24P0252 | OmarRamy997 |
| Aly Ahmed Mohamed Elsayed Eltallawy | 24P0279 | Aly-Tallawy |
| Ahmed Baher Amir Mahmoud El Damhougy | 24P0274 | ahmedbaher905-png |


## Repository

- GitHub: https://github.com/minamalak123/CSE382-Team-28-Hotel-Booking-ML
- Submitted commit SHA: 284458bd17c71fc2d14b499af05cce4f9a2a622f

## Environment Setup (Windows)

1. Install Python 3.10 or newer from https://www.python.org/downloads/
2. Clone the repository and open a terminal in the project folder.
3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate it:

```bash
.venv\Scripts\activate
```

5. Install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The raw data file is NOT stored in Git. To get it:

1. Download H2.csv from:
   https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
2. Save it as `data/raw/H2.csv`

## How to Run

Run the initial data validation script:

```bash
python src/data/validate_data.py
```

## Clustering (Task C)

Run from the project folder, in this order. Each script loads `data/raw/H2.csv`, rebuilds the
team split, fits the clustering preprocessor on TRAIN rows only, and writes tables and figures
to `outputs/clustering/` and fitted pipelines to `artifacts/` (not committed).

```bash
python -m src.data.split                        # once: saves the team's train/val/test split
python -m src.clustering.kmeans_baseline        # baselines: < 1 min each
python -m src.clustering.gmm_baseline
python -m src.clustering.agglomerative_baseline
python -m src.clustering.dbscan_baseline
python -m src.clustering.hdbscan_baseline
python -m src.clustering.tune kmeans            # tuning: kmeans / agglomerative ~1-2 min
python -m src.clustering.tune agglomerative
python -m src.clustering.tune gmm               # ~10 min
python -m src.clustering.tune dbscan            # ~15 min
python -m src.clustering.tune hdbscan           # ~60 min
python -m src.clustering.compare                # baseline-vs-tuned table + figure
python -m src.clustering.space_experiment       # feature-space choices, ~5 min
python -m src.evaluation.dimred_clustering      # clustering with vs without PCA, ~5 min
python -m src.inference.regression --build --gap-limited
streamlit run app.py
python -m pytest -q tests                       # all tests
```

Method, results, interpretation and the clustering leakage audit: `reports/Clustering.md`.
GUI (Streamlit app)

## Project Status

Milestone 1 (in progress): Milestone 1 Done.

