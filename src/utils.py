"""
utils.py — Shared utility functions
"""
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pandas as pd
import os

def save_plot(fig, name, folder='outputs/'):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(f'{folder}{name}.png', dpi=150, bbox_inches='tight')
    print(f"📊 Saved: {folder}{name}.png")

def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(12, 8))
    numeric = df.select_dtypes(include='number')
    sns.heatmap(numeric.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    ax.set_title('Feature Correlation Heatmap')
    return fig

def plot_feature_importance(model, feature_names):
    rf = model.estimators_[0]  # Extract RF from ensemble
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(12)
    fig = px.bar(
        importances, orientation='h',
        title='Top Feature Importances',
        labels={'value': 'Importance', 'index': 'Feature'},
        color=importances.values,
        color_continuous_scale='Teal'
    )
    return fig