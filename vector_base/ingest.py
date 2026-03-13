"""
ingest.py — Script de ingestão de documentos no ChromaDB local.

Execute uma vez (ou sempre que os documentos mudarem):
    python ingest.py
"""

import chromadb
from chromadb.utils.embedding_functions import AmazonBedrockEmbeddingFunction
from langchain_core.documents import Document
import boto3
import os
from dotenv import load_dotenv
load_dotenv()


CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "travel_knowledge"

TRAVEL_DOCS = [
    Document(page_content="Paris é melhor visitada na primavera (abril-maio) e outono (setembro-outubro). O clima é temperado e agradável para turismo.", metadata={"city": "paris", "topic": "clima"}),
    Document(page_content="Tokyo tem verões extremamente úmidos e quentes (julho-agosto). A melhor época é março-abril para ver as cerejeiras ou outubro-novembro.", metadata={"city": "tokyo", "topic": "clima"}),
    Document(page_content="New York em setembro e outubro oferece clima perfeito para explorar a cidade a pé, com temperaturas amenas entre 15-22°C.", metadata={"city": "new york", "topic": "clima"}),
    Document(page_content="São Paulo tem chuvas intensas de dezembro a março. A estação seca de junho a agosto é ideal para visitar, com temperaturas entre 15-22°C.", metadata={"city": "são paulo", "topic": "clima"}),
    Document(page_content="Para destinos tropicais como o Caribe, evite a temporada de furacões de junho a novembro. Janeiro a abril oferece clima ideal.", metadata={"topic": "clima_tropical"}),
    Document(page_content="Ao viajar para destinos com fusão horária significativa (jet lag), ajuste seu relógio imediatamente ao chegar e evite cochilos durante o dia.", metadata={"topic": "dicas_gerais"}),
    Document(page_content="Seguro viagem é obrigatório em países como Cuba e altamente recomendado em qualquer destino. Cobre emergências médicas, cancelamentos e bagagem.", metadata={"topic": "preparacao"}),
    Document(page_content="Para viagens internacionais, o passaporte deve ter validade mínima de 6 meses além da data de retorno. Alguns países exigem visto com antecedência.", metadata={"topic": "documentos"}),
    Document(page_content="Em destinos frios como Escandinávia e Canadá no inverno, temperaturas abaixo de -20°C são comuns. Invista em roupas técnicas e camadas.", metadata={"topic": "roupas_frio"}),
    Document(page_content="Destinos com alto índice UV como Austrália e Caribe exigem protetor solar FPS 50+ aplicado de 2 em 2 horas. Use roupas com proteção UV.", metadata={"topic": "saude_uv"}),
    Document(page_content="Ao viajar para países com riscos sanitários, verifique vacinação obrigatória (febre amarela, etc.) e leve repelente para mosquitos.", metadata={"topic": "saude_tropical"}),
    Document(page_content="Planeje atividades ao ar livre nas primeiras horas da manhã ou final da tarde para evitar o pico de calor em destinos quentes.", metadata={"topic": "atividades_calor"}),
    Document(page_content="Em cidades com metrô eficiente como Paris, Tokyo e NYC, o transporte público é mais rápido e econômico que táxi nos horários de pico.", metadata={"topic": "transporte"}),
    Document(page_content="Fotografar locais religiosos (templos, mesquitas, igrejas) pode exigir permissão. Vista-se adequadamente e respeite as regras do local.", metadata={"topic": "cultura"}),
    Document(page_content="Câmbio: evite trocar moeda em aeroportos (taxas altas). Use caixas eletrônicos locais ou cartões com zero IOF para melhores taxas.", metadata={"topic": "financas"}),
]


def ingest():
    print(f"Conectando ao ChromaDB em '{CHROMA_PATH}'...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    embedding_fn = AmazonBedrockEmbeddingFunction(
        session=boto3.Session(region_name="us-east-1"),
        model_name="amazon.titan-embed-text-v2:0",
    )

    # delete_collection garante que uma re-ingestão sempre parte do zero
    try:
        client.delete_collection(COLLECTION_NAME)
        print("Collection anterior removida.")
    except Exception:
        pass  # não existia ainda, tudo bem

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[str(i) for i in range(len(TRAVEL_DOCS))],
        documents=[doc.page_content for doc in TRAVEL_DOCS],
        metadatas=[doc.metadata for doc in TRAVEL_DOCS],
    )

    print(f"✅ {len(TRAVEL_DOCS)} documentos inseridos na collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    ingest()