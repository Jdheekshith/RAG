import fitz #to extract text from files
import google.generativeai as genai
from typing import List, Tuple
import logging
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
else:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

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

def chunk_embed(pdf_path:str,chunk_size:int=1000)->Tuple[List[str], List[List[float]]]:
    try:
        doc=fitz.open(pdf_path)
        text=""
        for page in doc:
            text+=page.get_text()
        doc.close()
        # Sanitize the extracted text
        text=sanitize_text(text)
        chunks=[]
        current_chunk=""
        words=text.split()

        for word in words:
            if len(current_chunk)+len(word)+1<=chunk_size:
                current_chunk+=word+" "
            else:
                chunks.append(current_chunk.strip())
                current_chunk=word+" "
        if current_chunk:
            chunks.append(current_chunk.strip())
        embeddings=[]
        for chunk in chunks:
            embedding=genai.embed_content(model="models/gemini-embedding-001",content=chunk,task_type="retrieval_document")["embedding"] #to extract in vector form
            embeddings.append(embedding)
        return chunks,embeddings
    except Exception as e:
        logger.error(f"Error in chunking and embedding PDF: {str(e)}")
        raise