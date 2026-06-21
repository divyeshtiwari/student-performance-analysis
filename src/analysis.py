import pandas as pd
import numpy as np
from pathlib import Path

PROCESSED_PATH = Path('data/processed/students_cleaned.csv')
PASS_THRESHOLD = 40


def load_data(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def add_pass_fail(df: pd.DataFrame, threshold: int = PASS_THRESHOLD) -> pd.DataFrame:
    df = df.copy()
    df['PassStatus'] = np.where(df['Score'] >= threshold, 'Pass', 'Fail')
    return df


def subject_avg_scores(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('Subject')['Score'].agg(['mean', 'std', 'count']).round(2).sort_values('mean', ascending=False)


def gender_performance(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('Gender')['Score'].describe().round(2)


def studygroup_performance(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('StudyGroup')['Score'].describe().round(2)


def pass_fail_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df['PassStatus'].value_counts().to_frame('Count').assign(
        Percentage=lambda x: (x['Count'] / x['Count'].sum() * 100).round(1)
    )


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot_table(
        index='StudentID', columns='Subject', values='Score', aggfunc='mean'
    )
    return pivot.corr().round(2)


def score_distribution_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df['Score'].describe().to_frame('Stats').round(2)


def run():
    df = load_data()
    df = add_pass_fail(df)

    print("=" * 50)
    print("STUDENT PERFORMANCE ANALYSIS REPORT")
    print("=" * 50)

    print("\n1. Subject-wise Average Scores:")
    print(subject_avg_scores(df).to_string())

    print("\n2. Gender-wise Performance:")
    print(gender_performance(df).to_string())

    print("\n3. Study Group Performance:")
    print(studygroup_performance(df).to_string())

    print("\n4. Pass/Fail Summary:")
    print(pass_fail_summary(df).to_string())

    print("\n5. Score Distribution:")
    print(score_distribution_stats(df).to_string())

    print("\n6. Correlation Matrix (Subject Pairs):")
    corr = correlation_matrix(df)
    print(corr.to_string())

    return df


if __name__ == '__main__':
    run()
