import matplotlib
matplotlib.use('TkAgg')   # shows popup window
from src import data_cleaning, analysis, visualization
#import matplotlib.pyplot as plt


def main():
    print("=" * 55)
    print("  STUDENT PERFORMANCE ANALYSIS PIPELINE")
    print("=" * 55)

    print("\n[Step 1/3] Data Cleaning")
    print("-" * 30)
    df_clean = data_cleaning.run()

    print("\n[Step 2/3] Analysis")
    print("-" * 30)
    df_analysis = analysis.run()

    print("\n[Step 3/3] Visualization")
    print("-" * 30)
    visualization.run()

    print("\n" + "=" * 55)
    print("  Pipeline completed successfully!")
    print("=" * 55)


if __name__ == '__main__':
    main()
