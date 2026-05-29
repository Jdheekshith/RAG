from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
import os
import google.generativeai as genai
from chunking import chunk_embed
from database import store_embeddings,retrieve
from dotenv import load_dotenv
from logger import log_output
from typing import List,Dict
import glob

load_dotenv()
api_key=os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("Set yout API key ")
genai.configure(api_key=api_key)

def process_multiple_pdfs(pdf_directory:str)->str:
    try:
        print("Processing all the PDFs in the given directory")
        all_chunks=[]
        all_embeddings=[]
        pdf_sources=[]
        pdf_files=glob.glob(os.path.join(pdf_directory,"*.pdf")) #find the path of files
        for pdf_path in pdf_files:
            print(f"Processing {os.path.basename(pdf_path)}....")

            chunks,embeddings=chunk_embed(pdf_path)
            tagged_chunks=[f"[Source: {os.path.basename(pdf_path)}]{chunk}" for chunk in chunks]
            all_chunks.extend(tagged_chunks)
            all_embeddings.extend(embeddings)
            pdf_sources.extend([pdf_path]*len(chunks))
        store_embeddings(all_embeddings,all_chunks,namespace="combined_knowledgebase")
        print(f"Successfully processed {len(pdf_files)} PDFs")
        return "combined_knowledgebase"
    except Exception as e:
        print(f"Error processing PDFs: {str(e)}")
        raise

def query_knowledge_base(user_question:str,namespace:str="combined_knowledgebase")->str:
    try:
        retrieved,scores,pages=retrieve(user_question,namespace=namespace)
        if not retrieved:
            return "No relevant information found in any of the document."
        context="\n".join(retrieved)

        llm=GoogleGenerativeAI(model="models/gemini-2.5-flash-lite",google_api_key=api_key,temperature=1.0,max_output_tokens=1024)
        prompt=PromptTemplate(template=("""Based on the following document contexts, provide a clear and concise answer to the question.Include the source document for any information you use in the answer.If the information is not found in the context, say so.Context: {context}Question: {question}"""),input_variables=["context","question"])
        chain=prompt|llm
        answer=chain.invoke({"context":context,"question":user_question})

        log_output("multiple_pdfs",user_question,retrieved,similarity_scores=scores,sources=pages,answer=answer,evaluation="TBD")
        return answer.strip()
    except Exception as e:
        print(f"Error in quering the knowledge base: {str(e)}")
        return f"An error occured: {str(e)}"