"""visualize placeholder
Functions:
- plot_feature_distribution(df, column)
"""
import matplotlib.pyplot as plt


def plot_feature_distribution(df, column):
    fig, ax = plt.subplots()
    ax.hist(df[column].dropna(), bins=30)
    ax.set_title(f"Distribution of {column}")
    return fig
