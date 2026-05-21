"""
dashboard.py
Dashboard interativo com Streamlit para visualização
dos resultados do pipeline AI Adoption Analytics.

Rodar: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(page_title='AI Adoption Analytics', page_icon='🤖',
                   layout='wide', initial_sidebar_state='expanded')

# ── estilos ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetric"] { background:#1e2530; border-radius:10px; padding:12px; }
h1 { color: #00a884; }
</style>""", unsafe_allow_html=True)

# ── carrega dados ─────────────────────────────────────────────────────────────
@st.cache_data
def load():
    path = 'data/processed/empresas_clean.csv'
    if not os.path.exists(path):
        st.error('Execute primeiro: python src/ingest.py && python src/transform.py')
        st.stop()
    return pd.read_csv(path)

df = load()

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image('https://img.icons8.com/fluency/96/artificial-intelligence.png', width=60)
st.sidebar.title('Filtros')
setores  = st.sidebar.multiselect('Setor', sorted(df['setor'].unique()), default=sorted(df['setor'].unique()))
portes   = st.sidebar.multiselect('Porte', df['porte'].unique(), default=df['porte'].unique())
mats     = st.sidebar.multiselect('Maturidade', df['maturidade'].unique(), default=df['maturidade'].unique())

filt = df[df['setor'].isin(setores) & df['porte'].isin(portes) & df['maturidade'].isin(mats)]

# ── header ────────────────────────────────────────────────────────────────────
st.title('🤖 AI Adoption Analytics Pipeline')
st.caption('Análise de maturidade em Inteligência Artificial nas empresas')
st.divider()

# ── KPIs ──────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Empresas analisadas',  f"{len(filt):,}")
c2.metric('Média de ferramentas', f"{filt['n_ferramentas'].mean():.1f}")
c3.metric('Budget médio (USD)',   f"${filt['budget_ia_anual'].mean():,.0f}")
c4.metric('Usam Copilot',         f"{filt['copilot'].mean():.0%}")
c5.metric('Score médio',          f"{filt['score_maturidade'].mean():.1f}/100")

st.divider()

# ── linha 1: maturidade + ferramentas ─────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader('Distribuição de Maturidade')
    cnt = filt['maturidade'].value_counts().reset_index()
    cnt.columns = ['maturidade', 'total']
    fig = px.pie(cnt, names='maturidade', values='total',
                 color_discrete_map={'Iniciante':'#ef4444','Intermediário':'#f59e0b','Avançado':'#22c55e'},
                 hole=0.45)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font_color='#e9edef', showlegend=True, height=320)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader('Score de Maturidade por Setor')
    by_setor = filt.groupby('setor')['score_maturidade'].mean().sort_values().reset_index()
    fig2 = px.bar(by_setor, x='score_maturidade', y='setor', orientation='h',
                  color='score_maturidade', color_continuous_scale='Greens',
                  labels={'score_maturidade':'Score médio','setor':'Setor'})
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font_color='#e9edef', height=320, coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── linha 2: budget + ferramentas ────────────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader('Budget de IA por Porte')
    fig3 = px.box(filt, x='porte', y='budget_ia_anual', color='porte',
                  color_discrete_map={'Pequena':'#60a5fa','Média':'#f59e0b','Grande':'#22c55e'},
                  labels={'budget_ia_anual':'Budget (USD)','porte':'Porte'})
    fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font_color='#e9edef', height=320, showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader('Adoção de Ferramentas de IA')
    tools = ['copilot','azure_openai','github_copilot','powerbi_ai']
    labels = ['Microsoft Copilot','Azure OpenAI','GitHub Copilot','Power BI + AI']
    vals   = [filt[t].mean()*100 for t in tools]
    fig4 = go.Figure(go.Bar(x=vals, y=labels, orientation='h',
                            marker_color=['#00a884','#0078d4','#6e40c9','#f59e0b'],
                            text=[f'{v:.0f}%' for v in vals], textposition='outside'))
    fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font_color='#e9edef', height=320, xaxis_range=[0,110],
                       xaxis_title='% de empresas')
    st.plotly_chart(fig4, use_container_width=True)

# ── linha 3: scatter ──────────────────────────────────────────────────────────
st.subheader('Budget vs Score de Maturidade')
fig5 = px.scatter(filt, x='budget_ia_anual', y='score_maturidade',
                  color='maturidade', size='n_ferramentas', hover_name='empresa',
                  hover_data=['setor','porte'],
                  color_discrete_map={'Iniciante':'#ef4444','Intermediário':'#f59e0b','Avançado':'#22c55e'},
                  labels={'budget_ia_anual':'Budget anual (USD)','score_maturidade':'Score de Maturidade'})
fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                   font_color='#e9edef', height=380)
st.plotly_chart(fig5, use_container_width=True)

# ── métricas do modelo ────────────────────────────────────────────────────────
st.divider()
st.subheader('📈 Resultado do Modelo ML (XGBoost)')
mp = 'data/processed/metricas.csv'
if os.path.exists(mp):
    m = pd.read_csv(mp).iloc[0]
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric('Accuracy',    f"{m['accuracy']:.2%}")
    mc2.metric('CV Accuracy', f"{m['cv_accuracy']:.2%}")
    mc3.metric('Modelo',      m['modelo'])
    cp = 'data/processed/confusion_matrix.png'
    ip = 'data/processed/feature_importance.png'
    if os.path.exists(cp) and os.path.exists(ip):
        ic1, ic2 = st.columns(2)
        ic1.image(cp, caption='Matriz de Confusão')
        ic2.image(ip, caption='Feature Importance')
else:
    st.info('Execute python src/model.py para ver os resultados do modelo aqui.')

# ── tabela ─────────────────────────────────────────────────────────────────────
st.divider()
st.subheader('📋 Dados completos')
st.dataframe(filt[['empresa','setor','porte','pais','n_ferramentas',
                    'budget_ia_anual','score_maturidade','maturidade']]\
             .sort_values('score_maturidade', ascending=False),
             use_container_width=True, height=300)
st.caption(f'Exibindo {len(filt)} de {len(df)} registros')