import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROCESSED_PATH = Path('data/processed/students_cleaned.csv')
OUTPUT_DIR = Path('output')
CHARTS_DIR = OUTPUT_DIR / 'charts'


def load_data(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _ensure_dirs():
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def _add_pass_fail(df: pd.DataFrame, threshold: int = 40) -> pd.DataFrame:
    df = df.copy()
    df['PassStatus'] = np.where(df['Score'] >= threshold, 'Pass', 'Fail')
    return df


def plot_subject_avg_scores(df: pd.DataFrame) -> None:
    _ensure_dirs()
    avg_scores = df.groupby('Subject')['Score'].mean().sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    colors = sns.color_palette('viridis', len(avg_scores))
    bars = plt.bar(avg_scores.index, avg_scores.values, color=colors)

    for bar, val in zip(bars, avg_scores.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{val:.1f}', ha='center', fontsize=10)

    plt.title('Subject-wise Average Score', fontsize=14, fontweight='bold')
    plt.xlabel('Subject')
    plt.ylabel('Average Score')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'avg_score_bar.png', dpi=150)
    plt.close()


def plot_score_distribution(df: pd.DataFrame) -> None:
    _ensure_dirs()
    subjects = df['Subject'].unique()
    n = len(subjects)
    cols = 3
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten()

    for i, subject in enumerate(sorted(subjects)):
        subset = df[df['Subject'] == subject]['Score']
        axes[i].hist(subset, bins=15, edgecolor='white', color='steelblue', alpha=0.7)
        axes[i].axvline(subset.mean(), color='red', linestyle='--', label=f'Mean: {subset.mean():.1f}')
        axes[i].set_title(f'{subject} (n={len(subset)})')
        axes[i].set_xlabel('Score')
        axes[i].set_ylabel('Frequency')
        axes[i].legend(fontsize=8)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle('Score Distribution by Subject', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'score_distribution.png', dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    _ensure_dirs()
    pivot = df.pivot_table(
        index='StudentID', columns='Subject', values='Score', aggfunc='mean'
    )
    corr = pivot.corr()

    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                mask=mask, linewidths=0.5, square=True,
                cbar_kws={'shrink': 0.8})
    plt.title('Correlation Heatmap of Subject Scores', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'correlation_heatmap.png', dpi=150)
    plt.close()


def plot_boxplot_gender(df: pd.DataFrame) -> None:
    _ensure_dirs()
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Subject', y='Score', hue='Gender')
    plt.title('Score Distribution by Subject and Gender', fontsize=14, fontweight='bold')
    plt.xlabel('Subject')
    plt.ylabel('Score')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Gender')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'boxplot_gender.png', dpi=150)
    plt.close()


def plot_pass_fail_pie(df: pd.DataFrame) -> None:
    _ensure_dirs()
    df = _add_pass_fail(df)
    pf_counts = df['PassStatus'].value_counts()

    plt.figure(figsize=(8, 8))
    colors = ['#4CAF50', '#FF6B6B']
    wedges, texts, autotexts = plt.pie(
        pf_counts.values,
        labels=pf_counts.index,
        autopct='%1.1f%%',
        startangle=90,
        colors=colors,
        explode=(0.05, 0.05),
        shadow=True,
        textprops={'fontsize': 12, 'fontweight': 'bold'}
    )
    for autotext in autotexts:
        autotext.set_fontsize(11)
    plt.title('Pass/Fail Distribution (Threshold: 40)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'pass_fail_pie.png', dpi=150)
    plt.close()


def run():
    df = load_data()

    print("Generating visualizations...")

    plot_subject_avg_scores(df)
    print("  - Subject-wise Average Score Bar Chart")

    plot_score_distribution(df)
    print("  - Score Distribution Histogram")

    plot_correlation_heatmap(df)
    print("  - Correlation Heatmap")

    plot_boxplot_gender(df)
    print("  - Box Plot by Gender")

    plot_pass_fail_pie(df)
    print("  - Pass/Fail Pie Chart")

    print(f"All charts saved to {CHARTS_DIR}/ and {OUTPUT_DIR}/")


if __name__ == '__main__':
    run()
