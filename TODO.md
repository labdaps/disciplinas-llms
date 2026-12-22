# TODO, disciplinas-llms

Painel Streamlit de sobreposição temática entre disciplinas da USP (TF-IDF, KMeans, UMAP e HDBSCAN). Repositório da org labdaps.

---

## STATUS ATUAL DO ROADMAP

### Concluido e deployado
- [x] **Painel Streamlit de sobreposição temática** (commit `9655caa`)
- [x] **Scraper Jupiterweb FSP/USP e 178 disciplinas de Saúde Pública** (LAB-51, commit `401c4ea`)
- [x] **Embeddings TF-IDF por ementa, objetivos e bibliografia** (LAB-52, commit `59149c7`)
- [x] **Grafo de similaridade por cosseno com spring layout e KMeans** (LAB-53, commit `7735ee1`)
- [x] **UMAP e HDBSCAN com 20 clusters, aba no Streamlit** (LAB-54, commit `6fb2086`)

### EM PROGRESSO (parado aqui, para retomar)
- Nada em andamento. Último commit da main: `6fb2086` (2026-07-09).

### PROXIMOS PASSOS NA ORDEM
- [ ] **Corrigir o README**: descreve FastAPI, React e uma arquitetura de backend LLM, mas o código é um app Streamlit único com TF-IDF (fonte: README.md, seções Arquitetura e Stack prevista; app.py). Não está claro se o roadmap LAB-13 a LAB-16 ainda vale: decidir antes de reescrever.
- [ ] **Conferir o uso da GROQ_API_KEY**: está em `.env.example` e o README fala de LLM, mas nenhum arquivo .py ou .js a referencia (grep em app.py e scripts/). Remover do .env.example ou implementar a classificação por LLM.

---

## INFRA
- App local com `streamlit run app.py`. Nenhum deploy, CI ou Makefile no repositório (a conferir se há deploy fora dele).
- Dependências Python em requirements.txt; Node só para os scrapers (package.json).

## HISTORICO
- A ideia original do README era um backend LLM (Claude) com FastAPI e frontend React ou Streamlit; o que existe é a variante Streamlit com TF-IDF.
