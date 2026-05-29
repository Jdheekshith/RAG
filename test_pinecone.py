from pinecone import Pinecone, ServerlessSpec
import os
from uuid import uuid4
import google.generativeai as genai

#pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pc = Pinecone(api_key="pcsk_422Ra5_RJPHDC8ZwWtMrP23467DNLTTiu17CaSwR6a8dupqTmNYzVw6xLJAPyydYqmYbV1")
index_name = "q-and-a-system"
embedding_dim = 768  # adjust as needed

# Create index if not exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=embedding_dim,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)

def store_embeddings(embeddings, chunks, namespace="default"):
    vectors = []
    for i, embedding in enumerate(embeddings):
        vectors.append({
            "id": str(uuid4()),
            "values": embedding,
            "metadata": {
                "text": chunks[i],
                "chunk_index": i
            }
        })
    index.upsert(vectors=vectors, namespace=namespace)

def retrieve(query, namespace="default", top_k=4):
    query_embedding = genai.embed_content(model="models/gemini-embedding-001", content=query, task_type="retrieval_query")["embedding"]

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace
    )

    chunks = []
    scores = []
    pages = []

    for match in results.get("matches", []):
        chunks.append(match["metadata"]["text"])
        scores.append(match["score"])
        pages.append(f"chunk {match['metadata']['chunk_index']}")

    return chunks, scores, pages
