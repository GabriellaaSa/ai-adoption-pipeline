# AI Adoption Analytics Pipeline

> End-to-end data science pipeline for analyzing and predicting AI maturity levels across companies.

---

## About

This project simulates a complete data pipeline applied to the topic of **Artificial Intelligence adoption in organizations**, covering tools such as Microsoft Copilot, Azure OpenAI, ChatGPT Enterprise, and data platforms.

The goal is to analyze adoption patterns by industry, company size, and region, and build a predictive model that classifies an organization's **AI maturity level** — Beginner, Intermediate, or Advanced.

---

## Pipeline Architecture

```
Data Generation -> Ingestion -> Transformation -> EDA -> ML Model -> Dashboard
    (ingest.py)   (transform.py)   (notebook)    (model.py)  (dashboard.py)
```

---

## Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Data | Pandas, DuckDB |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Notebook | Jupyter |
| Version Control | Git + GitHub |

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/GabriellaaSa/ai-adoption-pipeline.git
cd ai-adoption-pipeline
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the pipeline
```bash
python src/ingest.py
python src/transform.py
python src/model.py
```

### 5. Launch the dashboard
```bash
streamlit run app/dashboard.py
```

### 6. Open the notebook
```bash
jupyter notebook notebooks/eda_pipeline.ipynb
```

---

## Features

- Synthetic but realistic dataset generation (600+ companies)
- Data cleaning and normalization
- Feature engineering (maturity score, investment segmentation)
- Exploratory data analysis with rich visualizations
- XGBoost classification model with cross-validation
- Interactive Streamlit dashboard with filters
- SQL queries via DuckDB

---

## Dataset Variables

| Variable | Description |
|---|---|
| `company` | Fictional company name |
| `sector` | Industry sector |
| `size` | Small / Medium / Large |
| `country` | Headquarters country |
| `ai_tools` | Adopted AI tools |
| `n_tools` | Number of tools adopted |
| `copilot` | Uses Microsoft Copilot (0/1) |
| `azure_openai` | Uses Azure OpenAI (0/1) |
| `annual_ai_budget` | Annual AI investment (USD) |
| `maturity` | Level: Beginner / Intermediate / Advanced |

---

## Model Results

| Metric | Score |
|---|---|
| Accuracy | ~87% |
| F1-Score (macro) | ~85% |
| Model | XGBoost Classifier |

---

## Author

**Gabriella Sa**  
Business Analyst II — AI & Data  
[LinkedIn](https://www.linkedin.com/in/gabriella-sa/) · [GitHub](https://github.com/GabriellaaSa)

---

## License

MIT License