from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Depends
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import aiofiles
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredPowerPointLoader
import bs4
from langchain_community.document_loaders import WebBaseLoader
from fastapi.middleware.cors import CORSMiddleware
from typing  import Union, Annotated
from db import get_connection
from sqlmodel import Field, Session, SQLModel, create_engine, select



load_dotenv()
app = FastAPI()
MYSQL_URL = "mysql+pymysql://taman:Taman@2025@localhost:3306/myproject"

engine = create_engine(
    MYSQL_URL,
    pool_pre_ping=True,
)


# get_connection()

class Chat(SQLModel, table=True):
    chat_id: Union[int, None] = Field(default=None, primary_key=True)
    user_name: str = Field(index=True)
    message: str
    timestamp: str
    is_ai: bool
    secret_name: str


sqlite_file_name = "database.db"
sqlite_url = f"sqlite:///{sqlite_file_name}"

connect_args = {"check_same_thread": False}
engine = create_engine(sqlite_url, connect_args=connect_args)


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        print("✅ Database Session Created")
        yield session


SessionDep = Annotated[Session, Depends(get_session)]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],  # Replace with your frontend's origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global embeddings + vector store
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
vector_store = Chroma(
    embedding_function=embedding,
    persist_directory="chroma_db",
    collection_name="doc"
)

# Prompt template
prompt_template = """
You are a helpful AI assistant.

Use ONLY the context provided below to answer the question.
If the answer is not present in the context, say:
"I couldn't find this information in the uploaded document."

--------------------
Context:
{context}
--------------------

Question: {question}

Answer:
"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template
)

vector_store = None

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store
    file_path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(await file.read())
    if file.filename.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
    elif file.filename.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
        docs = loader.load()
    elif file.filename.endswith(".pptx"):
        loader = UnstructuredPowerPointLoader(file_path)
        docs = loader.load()
    else:
        return {"message": "Unsupported file type. Please upload a PDF or DOCX file."}
 
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory="chroma_db"
    )

    return {"message": "PDF uploaded and processed successfully!"}

@app.get("/ask")
def ask(question: str):
    # Retrieve relevant chunks
    docs = vector_store.similarity_search(question, k=4)
    context = "\n".join([doc.page_content for doc in docs])

    # Create prompt
    final_prompt = prompt.format(context=context, question=question)

    # Gemini LLM (⚠ will fail if quota finished)
    # llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
    llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2,
)
    response = llm.invoke(final_prompt)

    return {"answer": response.content}

@app.post("/website")
async def add_website(url: str):
    global vector_store

    loader = WebBaseLoader(
        web_paths=(url,)
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory="chroma_db"
    )

    return {"message": "Website content added successfully!"}
