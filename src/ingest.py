"""
ingest.py
Gera dataset sintético realista de adoção de IA nas empresas
e salva em data/raw/empresas.csv
"""

import pandas as pd
import numpy as np
import os
from faker import Faker

fake = Faker('pt_BR')
np.random.seed(42)
N = 600

SETORES = ['Mineração', 'Energia', 'Financeiro', 'Saúde', 'Varejo',
           'Tecnologia', 'Consultoria', 'Manufatura', 'Educação', 'Logística']

PORTES = ['Pequena', 'Média', 'Grande']

PAISES = ['Brasil', 'Brasil', 'Brasil', 'Brasil',
          'EUA', 'Portugal', 'Argentina', 'Chile', 'Colômbia']

FERRAMENTAS = ['Microsoft Copilot', 'Azure OpenAI', 'ChatGPT Enterprise',
               'Power BI + AI', 'Copilot Studio', 'GitHub Copilot',
               'Vertex AI', 'AWS Bedrock', 'Hugging Face', 'Databricks']

def gerar_ferramentas(porte, setor):
    """Empresas maiores e de tech adotam mais ferramentas."""
    base = {'Pequena': 1, 'Média': 3, 'Grande': 5}[porte]
    bonus = 2 if setor == 'Tecnologia' else 1 if setor in ['Consultoria', 'Financeiro'] else 0
    n = min(np.random.poisson(base + bonus), len(FERRAMENTAS))
    return np.random.choice(FERRAMENTAS, size=max(1, n), replace=False).tolist()

def gerar_budget(porte, n_ferramentas):
    base = {'Pequena': 15000, 'Média': 80000, 'Grande': 400000}[porte]
    return int(np.random.normal(base * (1 + 0.15 * n_ferramentas), base * 0.3))

def definir_maturidade(n_ferramentas, budget, copilot, azure):
    score = n_ferramentas * 10 + (budget / 10000) + copilot * 15 + azure * 20
    if score < 30:   return 'Iniciante'
    elif score < 70: return 'Intermediário'
    else:            return 'Avançado'

rows = []
for _ in range(N):
    porte   = np.random.choice(PORTES, p=[0.4, 0.35, 0.25])
    setor   = np.random.choice(SETORES)
    pais    = np.random.choice(PAISES)
    ferramentas = gerar_ferramentas(porte, setor)
    n_f     = len(ferramentas)
    copilot = int('Microsoft Copilot' in ferramentas or 'Copilot Studio' in ferramentas)
    azure   = int('Azure OpenAI' in ferramentas)
    github  = int('GitHub Copilot' in ferramentas)
    powerbi = int('Power BI + AI' in ferramentas)
    budget  = max(5000, gerar_budget(porte, n_f))
    anos_ti = np.random.randint(1, 30)
    funcionarios = {'Pequena': np.random.randint(10,100),
                    'Média':   np.random.randint(100,500),
                    'Grande':  np.random.randint(500,10000)}[porte]
    maturidade = definir_maturidade(n_f, budget, copilot, azure)

    rows.append({
        'empresa':          fake.company(),
        'setor':            setor,
        'porte':            porte,
        'pais':             pais,
        'ferramentas_ia':   ', '.join(ferramentas),
        'n_ferramentas':    n_f,
        'copilot':          copilot,
        'azure_openai':     azure,
        'github_copilot':   github,
        'powerbi_ai':       powerbi,
        'budget_ia_anual':  budget,
        'anos_mercado':     anos_ti,
        'funcionarios':     funcionarios,
        'maturidade':       maturidade,
    })

os.makedirs('data/raw', exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv('data/raw/empresas.csv', index=False)
print(f"✅ Dataset gerado: {len(df)} registros → data/raw/empresas.csv")
print(df['maturidade'].value_counts())