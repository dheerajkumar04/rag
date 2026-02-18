import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import tempfile

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# ----------------------------
# Initialize LLM
# ----------------------------
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant",
    temperature=0.1,
    max_tokens=1024
)

# ----------------------------
# Load embedding model
# ----------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("📄 Question Answering App")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type="pdf",
    accept_multiple_files=True
)

if uploaded_files:

    all_documents = []

    with st.spinner("Processing PDFs..."):

        for uploaded_file in uploaded_files:

            # Save each PDF temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                temp_path = tmp_file.name

            # Load PDF
            loader = PyPDFLoader(temp_path)
            documents = loader.load()
            all_documents.extend(documents)

        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_documents(all_documents)

        # Extract text
        texts = [doc.page_content for doc in chunks if doc.page_content.strip() != ""]

        if len(texts) == 0:
            st.error("No readable text found in uploaded PDFs.")
            st.stop()

        # Generate embeddings
        embeddings = embedding_model.encode(texts)
        embeddings = np.array(embeddings).astype("float32")

        # Create FAISS index
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)

    st.success("✅ All PDFs processed successfully!")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    query = st.chat_input("Ask a question from the uploaded PDFs")

    if query:

        # Display user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Embed query
        query_embedding = embedding_model.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")

        # Retrieve top 3 chunks
        D, I = index.search(query_embedding, k=3)
        retrieved_text = "\n\n".join([texts[i] for i in I[0]])

        # Build conversation history string
        conversation_history = ""
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                conversation_history += f"User: {msg['content']}\n"
            else:
                conversation_history += f"Assistant: {msg['content']}\n"

        # RAG Prompt with memory
        prompt = f"""
    You are a helpful assistant.

    Use the conversation history and context to answer the question concisely.

    Conversation History:
    {conversation_history}

    Context from PDFs:
    {retrieved_text}

    Current Question:
    {query}

    Answer:
    """

        response = llm.invoke([HumanMessage(content=prompt)])
        answer = response.content

        # Display assistant message
        with st.chat_message("assistant"):
            st.markdown(answer)

        # Save assistant response
        st.session_state.messages.append({"role": "assistant", "content": answer})
