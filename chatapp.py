import streamlit as st
from utils import (
    extract_text,
    split_document,
    embed,
    createCollection,
    storeEmbeddings,
    searchResults,
    generate_response,
    COLLECTION_NAME
)

st.title("🦜 Intelligent Chat App")

uploaded_file = st.sidebar.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file and "pdf_uploaded" not in st.session_state:
    with st.spinner("Processing file..."):
        file_content = extract_text(uploaded_file)
        chunks = split_document(file_content)
        embeddings = embed(chunks)

        st.session_state["file_content"] = file_content
        st.session_state["chunks"] = chunks
        st.session_state["embeddings"] = embeddings

        createCollection(COLLECTION_NAME)
        storeEmbeddings(COLLECTION_NAME, chunks, embeddings)

        st.session_state["pdf_uploaded"] = True

    st.sidebar.success("File processed successfully!")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Enter your query...")

if prompt and "pdf_uploaded" in st.session_state:
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state["messages"].append({"role": "user", "content": prompt})

    input_embedding = embed([prompt])[0]

    results = searchResults(input_embedding, COLLECTION_NAME)

    if results:
        relevant_texts = results[:10]
    else:
        relevant_texts = []

    if relevant_texts:
        context = "\n".join(relevant_texts)
        formatted_input = f"Context: {context}\n\nQuery: {prompt}"
        response = generate_response(formatted_input)
    else:
        response = "No relevant information found in the uploaded document."

    with st.chat_message("assistant"):
        st.write(response)

    st.session_state["messages"].append({"role": "assistant", "content": response})
