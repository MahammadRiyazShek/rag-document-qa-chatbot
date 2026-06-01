"""
Production RAG Backend — Azure OpenAI + LangChain + FAISS
Run: pip install -r requirements.txt && uvicorn rag_backend:app --reload
"""
import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader, TextLoader

app = FastAPI(title="RAG Document QA ChatBot API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Azure OpenAI config (set in environment)
AZURE_ENDPOINT  = os.getenv("AZURE_OPENAI_ENDPOINT", "https://YOUR-RESOURCE.openai.azure.com/")
AZURE_API_KEY   = os.getenv("AZURE_OPENAI_API_KEY", "")
EMBED_DEPLOY    = os.getenv("EMBED_DEPLOYMENT", "text-embedding-ada-002")
CHAT_DEPLOY     = os.getenv("CHAT_DEPLOYMENT", "gpt-4")
API_VERSION     = os.getenv("API_VERSION", "2024-02-15-preview")

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=AZURE_ENDPOINT, api_key=AZURE_API_KEY,
    azure_deployment=EMBED_DEPLOY, openai_api_version=API_VERSION
)
llm = AzureChatOpenAI(
    azure_endpoint=AZURE_ENDPOINT, api_key=AZURE_API_KEY,
    azure_deployment=CHAT_DEPLOY, openai_api_version=API_VERSION,
    temperature=0.2
)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)

vectorstore = None
qa_chain = None

class Query(BaseModel):
    question: str

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    """Upload, chunk, embed, and add to FAISS index."""
    global vectorstore, qa_chain
    contents = (await file.read()).decode("utf-8", errors="ignore")
    docs = splitter.create_documents([contents], metadatas=[{"source": file.filename}])
    if vectorstore is None:
        vectorstore = FAISS.from_documents(docs, embeddings)
    else:
        vectorstore.add_documents(docs)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True
    )
    return {"status": "indexed", "file": file.filename, "chunks": len(docs)}

@app.post("/api/ask")
async def ask(q: Query):
    """Run RAG query — retrieve top-k from FAISS, generate with Azure GPT-4."""
    if qa_chain is None:
        return {"error": "No documents indexed yet."}
    result = qa_chain.invoke({"query": q.question})
    return {
        "answer": result["result"],
        "sources": [{"source": d.metadata.get("source"), "snippet": d.page_content[:200]}
                    for d in result["source_documents"]]
    }

@app.get("/api/health")
def health():
    return {"status": "OK", "indexed": vectorstore is not None}
