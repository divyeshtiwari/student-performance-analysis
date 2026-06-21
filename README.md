# Student Performance Analysis

A data science project that analyzes student exam scores to uncover subject-wise performance trends and generate actionable insights for improving study strategies.

## Tech Stack

Python  |  Pandas  |  NumPy  |  Matplotlib  |  Seaborn

## Project Structure

```
student-performance-analysis/
  ├── data/
  │   ├── raw/
  │   │   └── students_raw.csv
  │   ├── processed/
  │   │   └── students_cleaned.csv
  │   └── proj.document.docx
  ├── src/
  │   ├── __init__.py
  │   ├── data_cleaning.py
  │   ├── analysis.py
  │   └── visualization.py
  ├── notebooks/
  │   └── analysis.ipynb
  ├── output/
  │   ├── correlation_heatmap.png
  │   └── charts/
  │       ├── avg_score_bar.png
  │       ├── score_distribution.png
  │       ├── boxplot_gender.png
  │       └── pass_fail_pie.png
  ├── main.py
  └── requirements.txt
```

## Pipeline

1. **Data Cleaning** — Handle missing values, standardize text fields, remove duplicates and outliers
2. **Analysis** — Compute subject-wise averages, pass/fail rates, gender/group comparisons, and correlations
3. **Visualization** — Generate bar charts, histograms, heatmaps, box plots, and pie charts

## Key Insights

- Mathematics shows highest score variability — students either excel or struggle
- Science and Mathematics scores are strongly correlated (r > 0.75)
- ~20-25% of students score below passing threshold (40) in at least one subject
- Female students consistently higher in English; gap narrows in STEM

## Usage

```bash
python main.py
```
