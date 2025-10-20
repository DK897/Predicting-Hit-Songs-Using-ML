import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_correlations():
    df = pd.read_csv("data/processed/spotify_cleaned.csv")
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig("reports/figures/correlation_heatmap.png")
    plt.show()
    print("✅ Saved correlation heatmap")

if __name__ == "__main__":
    plot_correlations()
