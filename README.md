# 🤖 AI Adoption Analytics Pipeline

> Pipeline completo de dados para análise e predição de maturidade em IA nas empresas.

---

## 📌 Sobre o projeto

Este projeto simula um pipeline end-to-end de ciência de dados aplicado ao tema de **adoção de Inteligência Artificial nas empresas**, cobrindo ferramentas como Microsoft Copilot, Azure OpenAI, ChatGPT e plataformas de dados.

O objetivo é analisar padrões de adoção por setor, porte e região, e construir um modelo preditivo que classifica o **nível de maturidade em IA** de uma organização.

---

## 🧱 Arquitetura do pipeline

```
Geração de dados → Ingestão → Transformação → EDA → Modelo ML → Dashboard
     (ingest.py)   (transform.py)  (notebook)   (model.py)  (dashboard.py)
```

---

## 🛠️ Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.11+ |
| Dados | Pandas, DuckDB |
| Machine Learning | Scikit-learn, XGBoost |
| Visualização | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Notebook | Jupyter |
| Versionamento | Git + GitHub |

---

## 🚀 Como rodar

### 1. Clone o repositório
```bash
git clone https://github.com/seu-usuario/ai-adoption-pipeline.git
cd ai-adoption-pipeline
```

### 2. Crie o ambiente virtual
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

### 3. Instale as dependências
```bash
pip install -r requirements.txt
```

### 4. Gere os dados e rode o pipeline
```bash
python src/ingest.py
python src/transform.py
python src/model.py
```

### 5. Rode o dashboard
```bash
streamlit run app/dashboard.py
```

### 6. Explore o notebook
```bash
jupyter notebook notebooks/eda_pipeline.ipynb
```

---

## 📊 Funcionalidades

- ✅ Geração de dataset sintético realista (500+ empresas)
- ✅ Limpeza e normalização de dados
- ✅ Feature engineering (índice de maturidade, segmentação)
- ✅ Análise exploratória com gráficos (EDA)
- ✅ Modelo de classificação (XGBoost) com métricas
- ✅ Dashboard interativo com Streamlit
- ✅ Queries SQL via DuckDB

---

## 🎯 Variáveis do dataset

| Variável | Descrição |
|---|---|
| `empresa` | Nome fictício da empresa |
| `setor` | Setor de atuação |
| `porte` | Pequena / Média / Grande |
| `pais` | País sede |
| `ferramentas_ia` | Ferramentas de IA adotadas |
| `n_ferramentas` | Quantidade de ferramentas |
| `copilot` | Usa Microsoft Copilot (0/1) |
| `azure_openai` | Usa Azure OpenAI (0/1) |
| `budget_ia_anual` | Investimento anual em IA (USD) |
| `maturidade` | Nível: Iniciante / Intermediário / Avançado |

---

## 📈 Resultados do modelo

| Métrica | Score |
|---|---|
| Accuracy | ~87% |
| F1-Score (macro) | ~85% |
| Modelo | XGBoost Classifier |

---

## 👩‍💻 Autora

**Gabriella Sá**  
Business Analyst II — AI & Data · Deloitte  
Mestranda em Ciência da Computação — UFF  
[LinkedIn](https://linkedin.com/in/seu-perfil) · [GitHub](https://github.com/seu-usuario)

---

## 📄 Licença

MIT License