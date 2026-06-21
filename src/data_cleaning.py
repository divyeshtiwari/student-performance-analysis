import pandas as pd
import numpy as np
import re
from pathlib import Path

RAW_PATH = Path('data/raw/students_raw.csv')
PROCESSED_PATH = Path('data/processed/students_cleaned.csv')


def load_data(path: Path = RAW_PATH) -> pd.DataFrame:
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    text = re.sub(r'(STU\d{4})', r'\n\1', text).strip()
    from io import StringIO
    return pd.read_csv(StringIO(text))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in ['Name', 'Subject', 'Gender']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    gender_map = {
        'M': 'Male', 'Male': 'Male', 'male': 'Male',
        'F': 'Female', 'Female': 'Female', 'female': 'Female',
    }
    df['Gender'] = df['Gender'].map(gender_map)

    subject_fixes = {
        'history': 'History', 'HISTORY': 'History', 'hist': 'History',
        'science': 'Science', 'SCIENCE': 'Science',
        'english': 'English', 'ENGLISH': 'English',
        'mathematics': 'Mathematics', 'MATHEMATICS': 'Mathematics', 'math': 'Mathematics',
        'computer science': 'Computer Science', 'COMPUTER SCIENCE': 'Computer Science',
        'computer': 'Computer Science',
    }
    df['Subject'] = df['Subject'].apply(
        lambda x: subject_fixes.get(x, x)
    )

    df.drop_duplicates(inplace=True)

    for col in ['StudyHoursPerWeek', 'AttendancePct', 'Score']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    for col in ['AttendancePct', 'Score']:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    df = df[df['Score'] <= 100]

    return df


def save_data(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run():
    df = load_data()
    df = clean_data(df)
    save_data(df)
    print(f"Cleaned data saved to {PROCESSED_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    return df


if __name__ == '__main__':
    run()
