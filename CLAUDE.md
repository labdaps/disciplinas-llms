# disciplinas-llms

## Estado e turno da noite
- Estado: ler TODO.md (EM PROGRESSO, depois PROXIMOS PASSOS NA ORDEM) e BACKLOG.md na raiz antes de agir. A /stop atualiza o TODO.md.
- Turno da noite (/night-review): branch noite/AAAA-MM-DD, relatório NOITE-AAAA-MM-DD.md na raiz, só commit local.
- Push de branch própria e PR em rascunho, quando o Fabiano pediu o trabalho: ok. Push na main, merge, deploy, publicação e envio externo: só com ok explícito dele (no turno da noite, nada disso).
- Segredo, .env e dado de paciente nunca entram em TODO, BACKLOG, CLAUDE.md ou relatório.

## Sobre
Painel Streamlit que mapeia a sobreposição temática entre disciplinas da USP (ementa, objetivos e conteúdo), com busca por tópico, grafo de similaridade, UMAP com clusters, heatmap e comparação. Repositório da org labdaps (LABDAPS, FSP/USP). O README ainda descreve FastAPI e React, que não existem no código (ver TODO).

## Comandos
- Instalar: `pip install -r requirements.txt`
- Rodar o app: `streamlit run app.py`
- Regenerar os dados derivados (cada um lê `data/embeddings_<fonte>.npz` e `data/meta_<fonte>.json`, gerados pelo primeiro): `python scripts/build_embeddings.py`, depois `python scripts/build_graph.py` e `python scripts/build_umap.py` (opção `--fonte`, padrão saude_publica).
- Scrapers (Playwright): `node scripts/scrape_jupiterweb.js` (gera data/saude_publica.json), `node scripts/scrape_disciplinas.js`, `python scripts/scrape_disciplinas.py`; `python scripts/criar_banco.py` cria o SQLite em data/disciplinas.db.
- Não há testes nem Makefile.

## Estrutura
- `app.py`: o app inteiro (abas Mapa, Grafo, UMAP, Heatmap, Comparar, Dados). Lê `data/disciplinas.json`, `data/graph_saude_publica.json` e `data/umap_saude_publica.json`.
- `data/`: JSONs versionados; embeddings, pkl, meta e o banco SQLite ficam no .gitignore.
- `scripts/`: scrapers e geração de embeddings, grafo e UMAP.
- `.streamlit/config.toml`: tema.
- `package.json`: só a dependência playwright dos scrapers em Node.
- `.env.example` lista GROQ_API_KEY, mas nenhum código a usa (ver TODO).
