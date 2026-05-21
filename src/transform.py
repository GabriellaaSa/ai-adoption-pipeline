"""
transform.py
Limpeza, normalização e feature engineering do dataset.
Salva em data/processed/empresas_clean.csv
"""

import pandas as pd
import numpy as np
import duckdb
import os

RAW  = 'data/raw/empresas.csv'
OUT  = 'data/processed/empresas_clean.csv'

def load(path):
    df = pd.read_csv(path)
    print(f"📥 Carregado: {df.shape[0]} linhas, {df.shape[1]} colunas")
    return df

def clean(df):
    before = len(df)
    df = df.drop_duplicates()
    df['budget_ia_anual'] = df['budget_ia_anual'].clip(lower=0)
    df['n_ferramentas']   = df['n_ferramentas'].clip(lower=1)
    print(f"🧹 Limpeza: {before - len(df)} duplicatas removidas")
    return df

def feature_engineering(df):
    # índice de maturidade contínuo (0–100)
    df['score_maturidade'] = (
        df['n_ferramentas'] * 8 +
        (df['budget_ia_anual'] / df['budget_ia_anual'].max()) * 30 +
        df['copilot']       * 12 +
        df['azure_openai']  * 15 +
        df['github_copilot']* 8 +
        df['powerbi_ai']    * 7
    ).clip(0, 100).round(2)

    # budget per capita
    df['budget_per_func'] = (df['budget_ia_anual'] / df['funcionarios']).round(2)

    # segmento de investimento
    q33, q66 = df['budget_ia_anual'].quantile([0.33, 0.66])
    df['seg_investimento'] = pd.cut(
        df['budget_ia_anual'],
        bins=[-1, q33, q66, float('inf')],
        labels=['Baixo', 'Médio', 'Alto']
    )

    # label encode maturidade
    mapa = {'Iniciante': 0, 'Intermediário': 1, 'Avançado': 2}
    df['maturidade_num'] = df['maturidade'].map(mapa)

    print("⚙️  Features criadas: score_maturidade, budget_per_func, seg_investimento")
    return df

def sql_summary(df):
    """Exemplo de análise com DuckDB/SQL direto no DataFrame."""
    con = duckdb.connect()
    con.register('empresas', df)
    result = con.execute("""
        SELECT setor,
               COUNT(*)                          AS total,
               ROUND(AVG(n_ferramentas), 1)      AS media_ferramentas,
               ROUND(AVG(budget_ia_anual), 0)    AS media_budget,
               ROUND(AVG(score_maturidade), 1)   AS score_medio
        FROM empresas
        GROUP BY setor
        ORDER BY score_medio DESC
    """).df()
    print("\n📊 Resumo por setor (DuckDB):")
    print(result.to_string(index=False))
    os.makedirs('data/processed', exist_ok=True)
    result.to_csv('data/processed/resumo_setor.csv', index=False)
    return result

def save(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n✅ Dataset processado salvo → {path}")

if __name__ == '__main__':
    df = load(RAW)
    df = clean(df)
    df = feature_engineering(df)
    sql_summary(df)
    save(df, OUT)