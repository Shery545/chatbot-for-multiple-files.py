import os
import zipfile
from pathlib import Path
import streamlit as st 
import tempfile

from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
from sentence_transformers import SentenceTransformer 

# ⚠️ Better to set this via env var; leaving as-is per your code
os.environ["OPENAI_API_KEY"] = "your api key here."

sent_model = SentenceTransformer("all-MiniLM-L6-v2")

st.set_page_config(page_title="Sheheryar's CV Chatbot", layout="wide")
st.title("RAG CHATBOT")
st.header("Upload one or more PDFs, or a ZIP containing PDFs")

# 👉 allow multiple files and zip
uploaded_files = st.file_uploader(
    "Upload PDFs or a ZIP of PDFs",
    type=["pdf", "zip"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"Received {len(uploaded_files)} file(s).")
    # one temp dir for everything
    tmp_dir_obj = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp_dir_obj.name)

    pdf_paths = []
    # Save uploads and expand any ZIPs
    for uf in uploaded_files:
        name = uf.name
        if name.lower().endswith(".zip"):
            zip_path = tmp_dir / name
            with open(zip_path, "wb") as f:
                f.write(uf.read())
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_dir)
        else:
            out_path = tmp_dir / name
            with open(out_path, "wb") as f:
                f.write(uf.read())
            pdf_paths.append(out_path)

    # also collect PDFs that came from inside ZIPs
    for p in tmp_dir.rglob("*.pdf"):
        if p not in pdf_paths:
            pdf_paths.append(p)

    if not pdf_paths:
        st.error("No PDFs found in the uploaded files/ZIPs.")
        st.stop()

    st.info(f"Found {len(pdf_paths)} PDF(s). Loading & chunking…")

    # Load all PDFs
    documents = []
    for p in pdf_paths:
        try:
            documents.extend(PyPDFLoader(str(p)).load())
        except Exception as e:
            st.warning(f"Skipped {p.name}: {e}")

    # Split into chunks
    with st.spinner("Splitting into chunks…"):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

    st.session_state["chunks"] = chunks
    st.success(f"✅ Done! Loaded {len(pdf_paths)} PDFs and created {len(chunks)} chunks.")

    # (Optional) preview a few chunks
    with st.expander("Preview first 5 chunks"):
        for i, c in enumerate(chunks[:5], 1):
            st.write(f"**Chunk {i}:**")
            st.write(c.page_content)
            st.write("---")

# Create embeddings button
if "chunks" in st.session_state:
    if st.button("Create embeddings"):
        with st.spinner("Creating embeddings & FAISS index…"):
            embeddings = OpenAIEmbeddings()
            vectorstore = FAISS.from_documents(st.session_state["chunks"], embeddings)
            st.session_state["vectorstore"] = vectorstore
        st.success("✅ Embeddings created successfully!")

# Q&A
if "vectorstore" in st.session_state:
    user_question = st.text_input("Ask a question about the uploaded documents:")
    if user_question:
        with st.spinner("Thinking…"):
            retriever = st.session_state["vectorstore"].as_retriever(search_kwargs={"k": 4})
            llm = ChatOpenAI(temperature=0)
            qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
            answer = qa_chain.run(user_question)

        st.markdown("### Answer:")
        st.write(answer)
