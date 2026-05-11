import streamlit as st
import warnings
warnings.filterwarnings("ignore")
from transformers import logging
logging.set_verbosity_error()

from pypdf import PdfReader

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from pypdf import PdfReader
from groq import Groq
from dotenv import load_dotenv
import os 
from langchain_core.documents import Document

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# get the api key 
groq_api_key=os.environ["GROQ_API_KEY"]


#streamlit page setup
st.set_page_config(
    page_title="AI Pdf Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title(" 📝AI Pdf Chatbot (RAG)")

# initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# show chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# upload pdf
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:

    pdf_reader = PdfReader(uploaded_file)

    text = ""

    # read pages
    for page in pdf_reader.pages:
        text += page.extract_text()

    st.write(text)

    # split into chunks
    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    # convert chunks into documents
    docs = [Document(page_content=chunk) for chunk in chunks]

    # create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # store in FAISS
    vectorstore = FAISS.from_documents(docs, embeddings)

    # user question
    question = st.text_input("Ask Question from PDF")

    if question:

        # search relevant chunks
        matched_docs = vectorstore.similarity_search(question)

        # combine context
        context = "\n".join(
            [doc.page_content for doc in matched_docs]
        )

        # create prompt
        prompt = f"""
        Answer the question using the context below.

        Context:
        {context}

        Question:
        {question}
        """

        # ask AI
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        answer = response.choices[0].message.content

        st.write(answer)

else:
    st.info("Please upload a PDF file")