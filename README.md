# Clustering-Based Analysis of Residential Energy Consumption Patterns

MSc dissertation code, Erjon Peci, CITY College, University of York Europe Campus.

Households from the London Smart Meters dataset are clustered by the shape of their
average daily electricity profile. Four algorithms are compared (K-means, DBSCAN,
Ward and K-Shape), and the resulting clusters are validated against the ACORN
neighbourhood classification.

## Setup

Python 3.13 on Windows. From the repository folder:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.lock.txt` pins the exact versions used for the results.

## Data

The dataset is public ([London Smart Meters on Kaggle](https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london), CC0, about 1.2 GB).
It is downloaded automatically by the pipeline, or on its own with:

```bash
python -m src.data.download
```

If Kaggle asks for credentials, place `kaggle.json` in `~/.kaggle/`.

## Run the pipeline

Rebuilds every table and figure in `outputs/` from the raw data (about 45 minutes):

```bash
python scripts/run_pipeline.py --config config/config.yaml
```

Run part of it:

```bash
python scripts/run_pipeline.py --from 7
python scripts/run_pipeline.py --only 2 3 --skip-download
```

## Run the tests

```bash
python -m pytest
```

## Launch the demo application

The app reads the saved results in `outputs/`, so it works without the raw data:

```bash
python -m streamlit run demo/app.py
```

Then open http://localhost:8501. It has five views: Overview, Cluster explorer,
Algorithm comparison, Household lookup and Validation.

## Repository layout

```
config/      all thresholds, paths and seeds (config.yaml)
src/         the analysis code, as importable modules
scripts/     one script per pipeline stage, plus run_pipeline.py
tests/       unit tests (pytest)
demo/        the Streamlit application
notebooks/   step-by-step inspection of each stage
outputs/     generated tables and figures
```
