import streamlit as st
import os
from app import process_multiple_pdfs,query_knowledge_base
from dotenv import load_dotenv

# Workaround for torch.classes issue with Streamlit
import sys
if 'torch' in sys.modules:
    try:
        import torch
        # Prevent Streamlit from examining torch.classes
        if hasattr(torch, '_classes'):
            torch._classes.__path__ = []
    except:
        pass

load_dotenv()

def initialize_session_state():
    if 'messages' not in st.session_state:
        st.session_state.messages=[]

    if 'namespace' not in st.session_state:
        st.session_state.namespace=None

def display_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])

def main():
    initialize_session_state()
    st.title("Document Q and A System")

    with st.sidebar:
        st.header("Upload documents")
        uploaded_files=st.file_uploader("Choose PDF files",type="pdf",accept_multiple_files=True)
        if uploaded_files:
            pdf_directory="pdfs"
            if not os.path.exists(pdf_directory):
                os.makedirs(pdf_directory)

            for uploaded_file in uploaded_files:
                file_path=os.path.join(pdf_directory,uploaded_file.name)
                with open(file_path,"wb") as f:
                    f.write(uploaded_file.getbuffer())
            if st.button("Process PDFs"):
                with st.spinner("Processing PDFs..."):
                    try:
                        namespace=process_multiple_pdfs(pdf_directory)  #to process the pdfs
                        st.session_state.namespace=namespace
                        st.success(f"Successfully processed the PDFs {uploaded_files}")

                    except Exception as e:
                        st.error(f"Error processing the PDFs: {str(e)}")
    st.subheader("Chat with your Documents")
    display_chat_history()

    if prompt:=st.chat_input("Ask questions related to your documents"):
        if not st.session_state.namespace:
            st.error("Upload and process the pdf first")
            return
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking  .."):
                try:
                    response=query_knowledge_base(prompt,st.session_state.namespace)
                    st.markdown(response)
                    st.session_state.messages.append({"role":"assistant","content":response})
                except Exception as e:
                    st.error(f"Error in processing the query: {str(e)}")
                    st.session_state.messages.append({"role":"assistant","content":f"Error in processing the query: {str(e)}"})

if __name__=="__main__":
    main()
