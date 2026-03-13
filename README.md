# Weather Travel Assistant

API multiagente para consultas de viagem e clima, construída com FastAPI, LangGraph, Bedrock, Chroma local e um servidor MCP local.

## O que o serviço faz

Fluxo principal:

1. Recebe uma pergunta em `POST /query`.
2. Aplica guardrail de entrada e produz uma decisão estruturada no `root_agent`.
3. Decide se precisa consultar clima, RAG, ambos ou nenhum.
4. Coleta dados de clima e MCP no `data_collector_agent`.
5. Executa RAG com Chroma local no `rag_agent`.
6. Sintetiza, refina e valida a resposta antes da entrega.

O endpoint de health está em `GET /health`.

## Arquitetura real

- [`main.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/main.py): expõe a API FastAPI e chama o grafo.
- [`graph.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/graph.py): define os nós, as arestas e o checkpointer.
- [`state.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/state.py): estado compartilhado entre os agentes.
- [`agents/root_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/root_agent.py): guardrail de entrada e roteamento via structured output.
- [`agents/data_collector_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/data_collector_agent.py): chama Open-Meteo, análise de conforto e MCP local.
- [`agents/rag_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/rag_agent.py): consulta a base vetorial local em `chroma_db`.
- [`agents/synthesis_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/synthesis_agent.py): síntese e refinamento da resposta.
- [`agents/validation_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/validation_agent.py): guardrail de saída, judge e retry.
- [`mcp_server/travel_mcp.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/mcp_server/travel_mcp.py): servidor MCP local iniciado como subprocesso.

## Dependências externas

- AWS Bedrock para geração e embeddings.
- Open-Meteo para clima e geocoding.
- PostgreSQL opcional para o checkpointer.
- Chroma local em [`chroma_db`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/chroma_db).

## Variáveis de ambiente

O projeto depende de credenciais e configuração de runtime. Os nomes exatos usados no código hoje incluem:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `AWS_DEFAULT_REGION`
- `DB_PATH`
- `LANGSMITH_API_KEY`
- `LANGSMITH_TRACING`
- `LANGSMITH_PROJECT`
- `LOG_LEVEL`

Observação: o checkpointer lê `DB_PATH` em [`graph.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/graph.py). O RAG usa `AWS_DEFAULT_REGION` em [`agents/rag_agent.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/agents/rag_agent.py).

## Execução local

Instale as dependências:

```bash
pip install -r requirements.txt
```

Suba a API:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Teste os endpoints:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Como está o clima em Paris e o que devo levar?"}'
```

## Docker

O repositório contém um [`Dockerfile`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/Dockerfile) e um [`docker-compose.yml`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/docker-compose.yml) para subir a API e rodar testes no mesmo ambiente do container.

Build:

```bash
docker build -t agent-mcp .
```

Run:

```bash
docker run --rm -p 8000:8000 --env-file .env agent-mcp
```

Com Compose:

```bash
docker compose up --build
```

Para derrubar:

```bash
docker compose down
```

## Testes

Há testes básicos de API e roteamento em [`tests/test_graph.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/tests/test_graph.py) e [`tests/test_main.py`](/Users/aurelianosancho/Documents/GitHub/agent-mcp/tests/test_main.py).

Para rodar:

```bash
python3 -m unittest discover -s tests -v
```

No container:

```bash
docker compose run --rm --profile test tests
```

## Limitações atuais

- O RAG depende de uma collection já existente no Chroma local.
- O MCP local é iniciado por subprocesso a cada requisição que precisa do destino.
- O cache é em memória e não é compartilhado entre processos.
- O judge usa o mesmo provedor de modelo do restante do pipeline.
