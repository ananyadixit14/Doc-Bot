import streamlit as st
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models
from qdrant_client import QdrantClient
import PyPDF2

load_dotenv()

KEY = os.getenv("KEY")
ENDPOINT = os.getenv("ENDPOINT")

DEPLOYMENT_NAME_CHAT = os.getenv("DEPLOYMENT_NAME_CHAT")
VERSION_CHAT = os.getenv("VERSION_CHAT")

VERSION_EMBED = os.getenv("VERSION_EMBED")
DEPLOYMENT_NAME_EMBED = os.getenv("DEPLOYMENT_NAME_EMBED")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

qdrant_client = QdrantClient(url = QDRANT_URL, api_key = QDRANT_API_KEY,timeout=60)

def extract_text(uploaded_files):
    pdf_reader = PyPDF2.PdfReader(uploaded_files)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def split_document(uploaded_files):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=100)
    chunks=text_splitter.split_text(uploaded_files)
    return chunks

def embed(chunks):
    embed_model = AzureOpenAIEmbeddings(
        azure_endpoint = ENDPOINT,
        api_key = KEY, 
        api_version = VERSION_EMBED,
        azure_deployment= DEPLOYMENT_NAME_EMBED
    )
    embeddings=embed_model.embed_documents(chunks)
    return embeddings

def createCollection(collection_name):
    qdrant_client.recreate_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE)
    )

def storeEmbeddings(collection_name, chunks, embeddings):
    batch_size=10
    payloads = [{"chunk": chunk} for chunk in chunks]
    points = [
        {"id": i, "vector": embedding, "payload": payloads[i]}
        for i, embedding in enumerate(embeddings)
    ]

    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        try:
            qdrant_client.upsert(
                collection_name=collection_name,
                wait=True,
                points=batch  
            )
        except Exception as e:
            print(f"Error storing batch {i//batch_size + 1}: {e}")

def searchResults(embeddings, collection_name):
    search_result = qdrant_client.search(
        collection_name=collection_name,
        query_vector=embeddings,
        limit=5
    )
    
    if not search_result:
        print("No results found.")
        return None
    
    relevant_texts = [res.payload["chunk"] for res in search_result]
    
    return relevant_texts

def generate_response(input_text): 
    model = AzureChatOpenAI(
        temperature=0.7,
        azure_endpoint=ENDPOINT,
        api_key=KEY, 
        api_version=VERSION_CHAT,
        azure_deployment=DEPLOYMENT_NAME_CHAT
    )

    system_prompt = """ 
    You are an intelligent AI assistant that provides precise and contextually relevant answers.
    - If a user uploads a document, you must answer based on the document content only.
    - If the document lacks relevant information, politely inform the user.
    - Keep responses concise and clear, but provide necessary details when required.
    - Maintain a formal yet friendly tone.
    - If the user asks an unrelated question, acknowledge it but suggest returning to document-based queries.
    """

    formatted_input = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": input_text}
    ]

    response = model.invoke(formatted_input)

    if hasattr(response, 'content'):
        return response.content
    else:
        return "Unable to generate a response."
