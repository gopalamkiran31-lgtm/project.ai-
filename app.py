from utils.pdf_reader import load_documents
from utils.chunker import chunk_text
from utils.embeddings import (
    create_embeddings,
    create_question_embedding
)
from utils.groq_helper import get_answer

import time
import streamlit as st
import os
import utils.faiss_helper as fh

# Create documents folder if not exists
DOCUMENT_FOLDER = "documents"
os.makedirs(DOCUMENT_FOLDER, exist_ok=True)

st.set_page_config(
    page_title="Company Knowledge Assistant",
    page_icon="📚"
)

st.title("📚 AI-Powered Company Knowledge Assistant")



if "messages" not in st.session_state:
    st.session_state["messages"] = []

uploaded_files = st.file_uploader(
    "Upload Company Documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True
)
# Save uploaded files

if uploaded_files:

    # Remove old files first

    for old_file in os.listdir(DOCUMENT_FOLDER):

        old_file_path = os.path.join(
            DOCUMENT_FOLDER,
            old_file
        )

        if os.path.isfile(old_file_path):

            os.remove(old_file_path)

    # Save new files

    for file in uploaded_files:

        file_path = os.path.join(
            DOCUMENT_FOLDER,
            file.name
        )

        with open(file_path, "wb") as f:

            f.write(
                file.getbuffer()
            )

        st.success(
            f"Saved: {file.name}"
        )

# Process Documents Button
process = st.button("Process Documents")

if st.button("Start New Session"):

    st.session_state.clear()
    for file in os.listdir(
        DOCUMENT_FOLDER
    ):

        file_path = os.path.join(
            DOCUMENT_FOLDER,
            file
        )

        if os.path.isfile(
            file_path
        ):
            os.remove(
                file_path
            )

    st.rerun()

if process:

    df = load_documents(DOCUMENT_FOLDER)

    # Use all uploaded documents
    text = " ".join(df["content"])

    chunks = chunk_text(text)

    embeddings = create_embeddings(chunks)

    index = fh.create_faiss_index(
        embeddings
    )

    

    st.session_state["processed"] = True
    st.session_state["chunks"] = chunks
    st.session_state["embeddings"] = embeddings
    st.session_state["index"] = index
    


    st.metric("Total Chunks",len(chunks))

    st.metric("Embedding Dimension",embeddings.shape[1])

# After processing
if st.session_state.get("processed", False):

    for message in st.session_state["messages"]:

        with st.chat_message(
            message["role"]):
            st.write(message["content"])

    chunks = st.session_state["chunks"]
    embeddings = st.session_state["embeddings"]
    index = st.session_state["index"]

    st.subheader("Total Chunks")
    st.write(len(chunks))

    

    question = st.chat_input(
        "Ask a Question"
    )

    if question:

        question_embedding = create_question_embedding(
            question
        )

        results = fh.search_faiss(
            question_embedding,
            index,
            chunks
        )

        if len(results) == 0:

            st.warning(
                "No relevant information found.")

            st.stop()

        context = "\n\n".join(
            [result["chunk"] for result in results]
        )

        with st.spinner(
            "Generating answer..."
        ):

            start_time = time.time()

            answer = get_answer(
                question,
                context
            )
            st.session_state["messages"].append({"role": "user","content": question})

            st.session_state["messages"].append({"role": "assistant","content": answer})

            end_time = time.time()

        st.caption(
            f"Response Time: {end_time - start_time:.2f} sec")

        st.session_state["messages"].append({
            "role": "user",
            "content": question})

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer
        })


        with st.chat_message("user"):
            st.write(question)

            
        with st.chat_message("assistant"):
            st.write(answer)

        

        st.write(
        f"Top Score: {results[0]['score']:.4f}"
)

        st.write(f"Top Score: {results[0]['score']:.4f}")

        with st.expander(
            "View Sources Used"
        ):

            for i, result in enumerate(results):

                st.markdown(
                    f"### Source {i+1}"
                )

                st.write(
                    result["chunk"]
                )

                st.write(
                    f"Score: {result['score']:.4f}"
                )