"""
agents/rag_agent.py — Agente RAG com Multi-Query.

Pré-requisito: rode python ingest.py antes de usar este agente.
"""

import asyncio
import chromadb
from chromadb.utils.embedding_functions import AmazonBedrockEmbeddingFunction
from utils.llm import model_aws
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel
from state import GraphState, RAGResult
from utils.cache import rag_cache
from utils.logger import get_logger
import boto3
import os

logger = get_logger("RAGAgent")

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "travel_knowledge"


class MultiQueryOutput(BaseModel):
    queries: list[str]


class RAGAgent:
    def __init__(self, n_queries: int = 3, k_per_query: int = 3):
        self.n_queries = n_queries
        self.k_per_query = k_per_query
        self.llm = model_aws()
        self._collection = None

        self._embedding_fn = AmazonBedrockEmbeddingFunction(
                                session=boto3.Session(region_name=os.getenv("AWS_REGION", "us-east-1")),
                                model_name="amazon.titan-embed-text-v2:0",
                            )

    def _get_collection(self):
        """Conecta à collection existente (lazy loading). Falha se ingest.py não foi rodado."""
        if self._collection is None:
            logger.info(f"Conectando ao ChromaDB local em '{CHROMA_PATH}'...")
            client = chromadb.PersistentClient(path=CHROMA_PATH)

            self._collection = client.get_collection( 
                name=COLLECTION_NAME,
                embedding_function=self._embedding_fn,
            )
            logger.info(f"Collection carregada com {self._collection.count()} documentos.")

        return self._collection

    async def _generate_queries(self, original_query: str) -> list[str]:
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Você é um especialista em viagens e clima. 
                            Dado uma pergunta de usuário, gere EXATAMENTE {self.n_queries} variações diferentes da pergunta
                            para buscar em uma base de conhecimento de viagens.

                            Cada variação deve:
                            - Focar em um ângulo diferente (clima, preparação, atividades, cultura, saúde)
                            - Ser concisa e específica para busca semântica
                            - Estar em português

                            Retorne APENAS as queries separadas por newline, sem numeração."""),
                                        ("user", "Pergunta original: {query}"),
        ])
        chain = prompt | self.llm | StrOutputParser()
        result = await chain.ainvoke({"query": original_query})
        queries = [q.strip() for q in result.strip().split("\n") if q.strip()]
        queries = [original_query] + queries[:self.n_queries - 1]
        logger.info(f"Queries geradas ({len(queries)}): {queries}")
        return queries

    async def _retrieve_for_query(self, query: str, collection) -> list[Document]:
        results = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: collection.query(
                query_texts=[query],
                n_results=self.k_per_query,
                include=["documents", "metadatas"],
            )
        )
        return [
            Document(page_content=content, metadata=metadata)
            for content, metadata in zip(results["documents"][0], results["metadatas"][0])
        ]

    async def run(self, state: GraphState) -> dict:
        query = state["user_query"]

        cached = rag_cache.get(f"rag:{query}")
        if cached:
            return {"rag_result": cached, "cache_hit": True}

        try:
            logger.info(f"RAG Multi-Query iniciado para: '{query[:60]}...'")

            queries = await self._generate_queries(query)

            collection = self._get_collection()
            tasks = [self._retrieve_for_query(q, collection) for q in queries]
            all_results = await asyncio.gather(*tasks)

            seen = set()
            unique_docs = []
            for docs in all_results:
                for doc in docs:
                    key = doc.page_content[:100]
                    if key not in seen:
                        seen.add(key)
                        unique_docs.append(doc)

            logger.info(f"Recuperados {len(unique_docs)} chunks únicos após dedup")

            context = "\n\n".join([f"[{i+1}] {d.page_content}" for i, d in enumerate(unique_docs)])
            synth_prompt = ChatPromptTemplate.from_messages([
                ("system", """Você é um especialista em viagens. Com base nos trechos recuperados,
                            sintetize informações úteis e relevantes para responder à pergunta do usuário.
                            Seja conciso, prático e organize em 2-4 pontos principais.
                            Responda em português."""),
                ("user", "Pergunta: {query}\n\nInformações recuperadas:\n{context}"),
            ])
            chain = synth_prompt | self.llm | StrOutputParser()
            synthesis = await chain.ainvoke({"query": query, "context": context})

            result = RAGResult(
                queries_used=queries,
                retrieved_chunks=[d.page_content for d in unique_docs],
                travel_tips=synthesis,
                sources_count=len(unique_docs),
            )

            rag_cache.set(f"rag:{query}", result)
            logger.info(f"RAG concluído: {result.sources_count} chunks, {len(queries)} queries")
            return {"rag_result": result}

        except Exception as e:
            logger.error(f"Erro no RAG Agent: {e}")
            fallback_result = RAGResult(
                queries_used=[query],
                retrieved_chunks=[],
                travel_tips="Dica geral: sempre contrate seguro viagem e verifique os requisitos de entrada do país destino com antecedência.",
                sources_count=0,
            )
            return {"rag_result": fallback_result, "error_log": state.get("error_log", []) + [f"RAG error: {e}"]}


rag_agent = RAGAgent()