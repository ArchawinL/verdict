from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TextSplitter, RecursiveCharacterTextSplitter
import os 


# Takes in file_path (potentially needs to be changed) and outputs a retriever for indexing the context
def embed_pdf(file_path) -> Chroma.as_retriever:

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    loader = PyPDFLoader(file_path)
    document = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunked_documents = text_splitter.split_documents(document)


    db_location = "./database"

    vector_store = Chroma(
        collection_name="context",
        persist_directory=db_location,
        embedding_function=embeddings
        
    )

    vector_store.add_documents(chunked_documents)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever


