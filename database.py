import os
from pinecone import Pinecone,ServerlessSpec
from dotenv import load_dotenv
from uuid import uuid4
import google.generativeai as genai
import logging
from typing import List,Tuple
import unicodedata

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger=logging.getLogger(__name__)

def sanitize_text(text: str) -> str:
    """Remove problematic Unicode characters and convert to ASCII-safe format"""
    # Replace common problematic Unicode characters with ASCII equivalents
    replacements = {
        '\u2019': "'",  # Right single quotation mark
        '\u2018': "'",  # Left single quotation mark
        '\u201c': '"',  # Left double quotation mark
        '\u201d': '"',  # Right double quotation mark
        '\u2013': '-',  # En dash
        '\u2014': '-',  # Em dash
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # Remove other problematic characters
    text = ''.join(c if ord(c) < 128 else ' ' for c in text)
    return text

try:
    pc=Pinecone(api_key="pcsk_422Ra5_RJPHDC8ZwWtMrP23467DNLTTiu17CaSwR6a8dupqTmNYzVw6xLJAPyydYqmYbV1")
    logger.info("Pinecone client initialized successfully")
    index_name="q-and-a-system"
    embedding_dim=3072
    if index_name in pc.list_indexes().names():
        # Check if existing index has correct dimensions
        existing_index = pc.describe_index(index_name)
        if existing_index.dimension != embedding_dim:
            logger.info(f"Index {index_name} has wrong dimensions ({existing_index.dimension}), recreating...")
            pc.delete_index(index_name)
            pc.create_index(name=index_name,dimension=embedding_dim,metric="cosine",spec=ServerlessSpec(cloud="aws",region="us-east-1"))
            logger.info(f"Recreated index: {index_name}")
        else:
            logger.info(f"Index {index_name} already exists with correct dimensions")
    else:
        logger.info(f"Creating new index: {index_name}")
        pc.create_index(name=index_name,dimension=embedding_dim,metric="cosine",spec=ServerlessSpec(cloud="aws",region="us-east-1"))
    index=pc.Index(index_name)
    logger.info(f"Connected to index: {index_name}")
except Exception as e:
    logger.error(f"Initialization error: {str(e)}")
    raise

def store_embeddings(embeddings:List[List[float]],chunks:List[str],namespace:str="default")->None:
    try:
        vector_to_upsert=[]
        for i,(embedding,chunk) in enumerate(zip(embeddings,chunks)):
            # Sanitize the chunk text to remove problematic Unicode characters
            clean_chunk=sanitize_text(chunk)
            vector={"id":str(uuid4()),"values":embedding,"metadata":{"text":clean_chunk,"chunk_index":i}}
            vector_to_upsert.append(vector)
        index.upsert(vectors=vector_to_upsert,namespace=namespace)
        logger.info(f"Successfully stored {len(vector_to_upsert)} vectors in namespace:{namespace}")
    except Exception as e:
        logger.error(f"Error storing embeddings: {str(e)}")
        raise

def retrieve (query:str,namespace:str="default",top_k:int=4)->Tuple[List[str],List[float],List[str]]:
    try:
        query_embedding=genai.embed_content(model="models/gemini-embedding-001",content=query,task_type="retrieval_query")["embedding"]
        results=index.query(vector=query_embedding,top_k=top_k,include_metadata=True,namespace=namespace)
        chunks=[]
        scores=[]
        pages=[]
        for match in results.get("matches",[]):
            chunks.append(match["metadata"]["text"])
            scores.append(match["score"])
            pages.append(f"Chunk {match['metadata']['chunk_index']}")
        return chunks,scores,pages
    except Exception as e:
        logger.error(f"Error in retrieval: {str(e)}")
        raise
