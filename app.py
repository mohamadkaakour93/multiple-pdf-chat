import streamlit as st
# from dotenv import load_dotenv
from pypdf import PdfReader
from langchain.text_splitter import CharacterTextSplitter

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS

# --- (LLM + Memory) -> Désactivés car RAM insuffisante ---
# from langchain.memory import ConversationBufferMemory
# from langchain.chains import ConversationalRetrievalChain
# from langchain_community.llms import Ollama

from htmlTemplates import css, bot_template, user_template


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def get_vectorstore(text_chunks):
    embeddings = FastEmbedEmbeddings()
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore


# --- (LLM + Conversational RAG) -> À activer si machine OK (RAM) ---
# def get_conversation_chain(vectorstore):
#     llm = Ollama(model="phi3:mini")  # ou mistral, etc. si assez de RAM
#     memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
#     conversation_chain = ConversationalRetrievalChain.from_llm(
#         llm=llm,
#         retriever=vectorstore.as_retriever(),
#         memory=memory
#     )
#     return conversation_chain


# --- (LLM chat UI) -> version avec templates bot/user si LLM activé ---
# def handle_userinput(user_question):
#     response = st.session_state.conversation({'question': user_question})
#     st.session_state.chat_history = response['chat_history']
#     for i, message in enumerate(st.session_state.chat_history):
#         if i % 2 == 0:
#             st.write(user_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)
#         else:
#             st.write(bot_template.replace("{{MSG}}", message.content), unsafe_allow_html=True)


def handle_userinput(user_question):
    """
    Retrieval-only:
    - Pas de LLM
    - Pas de mémoire conversationnelle
    - On affiche les passages les plus proches (FAISS similarity search)
    """
    if "vectorstore" not in st.session_state or st.session_state.vectorstore is None:
        st.warning("Upload des PDFs puis clique sur Process d'abord.")
        return

    docs = st.session_state.vectorstore.similarity_search(user_question, k=4)

    st.write("### Passages les plus pertinents :")
    for i, d in enumerate(docs, 1):
        st.write(f"**Source {i}**")
        st.write(d.page_content)
        st.write("---")


def main():
    # load_dotenv()
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.write(css, unsafe_allow_html=True)

    # --- Session state ---
    # if "conversation" not in st.session_state:
    #     st.session_state.conversation = None
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    st.header("chat with multiple PDFs :books:")

    user_question = st.text_input("Ask a question about your documents:")
    if user_question:
        handle_userinput(user_question)

    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'",
            accept_multiple_files=True
        )

        if st.button("Process"):
            if not pdf_docs:
                st.warning("Ajoute au moins un PDF.")
                return

            with st.spinner("Processing"):
                # 1) get the PDFs text
                raw_text = get_pdf_text(pdf_docs)

                # 2) get the text chunks
                text_chunks = get_text_chunks(raw_text)

                # 3) create vector store
                vectorstore = get_vectorstore(text_chunks)

                # ✅ Stocker le vectorstore pour retrieval-only
                st.session_state.vectorstore = vectorstore

                # --- (LLM mode) -> si RAM suffisante ---
                # st.session_state.conversation = get_conversation_chain(vectorstore)

                st.success("Index construit ✅ Tu peux poser tes questions.")


if __name__ == "__main__":
    main()
