"""
model.py
Treina modelo XGBoost para classificar maturidade em IA.
Salva métricas em data/processed/metricas.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.metrics         import classification_report, confusion_matrix, accuracy_score
from xgboost                 import XGBClassifier

DATA = 'data/processed/empresas_clean.csv'
OUT  = 'data/processed'

FEATURES = ['n_ferramentas', 'copilot', 'azure_openai', 'github_copilot',
            'powerbi_ai', 'budget_ia_anual', 'anos_mercado', 'funcionarios',
            'score_maturidade', 'budget_per_func']

def load_and_encode(path):
    df = pd.read_csv(path)
    le_porte  = LabelEncoder()
    le_setor  = LabelEncoder()
    df['porte_enc'] = le_porte.fit_transform(df['porte'])
    df['setor_enc'] = le_setor.fit_transform(df['setor'])
    features = FEATURES + ['porte_enc', 'setor_enc']
    X = df[features]
    y = df['maturidade_num']
    return X, y, df

def train(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        use_label_encoder=False, eval_metric='mlogloss', random_state=42
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)
    cv     = cross_val_score(model, X, y, cv=5, scoring='accuracy').mean()
    print(f"\n🎯 Accuracy:     {acc:.2%}")
    print(f"📐 CV-5 Accuracy: {cv:.2%}")
    print("\n📋 Classification Report:")
    print(classification_report(y_te, y_pred, target_names=['Iniciante','Intermediário','Avançado']))
    return model, X_te, y_te, y_pred, acc, cv

def plot_confusion(y_te, y_pred, out):
    cm = confusion_matrix(y_te, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=['Iniciante','Interm.','Avançado'],
                yticklabels=['Iniciante','Interm.','Avançado'], ax=ax)
    ax.set_title('Matriz de Confusão — Maturidade em IA', fontsize=13, fontweight='bold')
    ax.set_ylabel('Real'); ax.set_xlabel('Previsto')
    plt.tight_layout()
    os.makedirs(out, exist_ok=True)
    plt.savefig(f'{out}/confusion_matrix.png', dpi=150)
    plt.close()
    print(f"💾 Salvo: {out}/confusion_matrix.png")

def plot_importance(model, feature_names, out):
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7,5))
    imp.plot(kind='barh', ax=ax, color='#00a884')
    ax.set_title('Feature Importance — XGBoost', fontsize=13, fontweight='bold')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(f'{out}/feature_importance.png', dpi=150)
    plt.close()
    print(f"💾 Salvo: {out}/feature_importance.png")

def save_metrics(acc, cv, out):
    pd.DataFrame([{'accuracy': round(acc,4), 'cv_accuracy': round(cv,4),
                   'modelo': 'XGBoostClassifier'}]).to_csv(f'{out}/metricas.csv', index=False)
    print(f"💾 Salvo: {out}/metricas.csv")

if __name__ == '__main__':
    X, y, df = load_and_encode(DATA)
    model, X_te, y_te, y_pred, acc, cv = train(X, y)
    plot_confusion(y_te, y_pred, OUT)
    plot_importance(model, X.columns.tolist(), OUT)
    save_metrics(acc, cv, OUT)
    print("\n✅ Pipeline de modelagem concluído!")