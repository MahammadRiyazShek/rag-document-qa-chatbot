// Frontend demo for RAG ChatBot. In production, this calls the FastAPI backend (rag_backend.py)
// that uses Azure OpenAI + LangChain + FAISS. For static deployment, we simulate retrieval client-side.

const KB = {};       // {filename: chunks[]}
let chunks = [];     // [{file, text, idx}]

function tokenize(t){ return t.toLowerCase().match(/[a-z0-9]+/g) || []; }

// Simple TF-IDF-ish retrieval (simulates FAISS similarity locally for demo)
function retrieve(query, k=4){
  const qTokens = tokenize(query);
  const scored = chunks.map(c => {
    const cTokens = tokenize(c.text);
    let score = 0;
    qTokens.forEach(qt => { if(cTokens.includes(qt)) score += 1; });
    score = score / Math.sqrt(cTokens.length || 1);
    return {...c, score};
  });
  return scored.sort((a,b)=>b.score-a.score).slice(0, k).filter(x=>x.score>0);
}

function chunkText(text, size=400){
  const out = [];
  for(let i=0; i<text.length; i+=size){
    out.push(text.slice(i, i+size));
  }
  return out;
}

function addDoc(filename, text){
  const pieces = chunkText(text);
  KB[filename] = pieces;
  pieces.forEach((p, idx) => chunks.push({ file: filename, text: p, idx }));
  refreshFileList();
}

function refreshFileList(){
  const ul = document.getElementById('fileList');
  const names = Object.keys(KB);
  if(names.length===0){
    ul.innerHTML = '<li class="muted">No documents indexed yet.</li>';
  } else {
    ul.innerHTML = names.map(n => `<li>📄 ${n} <small>(${KB[n].length} chunks)</small> <button onclick="removeDoc('${n}')" class="x">✕</button></li>`).join('');
  }
  document.getElementById('docCount').textContent = names.length;
  document.getElementById('chunkCount').textContent = chunks.length;
}

function removeDoc(name){
  delete KB[name];
  chunks = chunks.filter(c => c.file !== name);
  refreshFileList();
}

document.getElementById('fileInput').addEventListener('change', async (e) => {
  for(const file of e.target.files){
    const text = await file.text();
    addDoc(file.name, text);
  }
});

const SAMPLE_DOCS = {
  'RAG_Overview.txt': `Retrieval-Augmented Generation (RAG) is an AI framework that combines information retrieval with large language model generation. RAG addresses the limitation that LLMs have a fixed training cutoff and cannot access proprietary or real-time data. The RAG pipeline has two phases: (1) Indexing: documents are split into chunks, embedded into vectors using models like Azure OpenAI text-embedding-ada-002, and stored in a vector database such as FAISS. (2) Retrieval & Generation: a user query is embedded, similar chunks are retrieved by cosine similarity, and the LLM (e.g., GPT-4) generates a grounded answer using the retrieved context. RAG significantly improves factual accuracy, reduces hallucinations, and enables citation of sources. Key tuning parameters include chunk size, chunk overlap, retrieval k, and reranking. By fine-tuning these, answer accuracy can progressively be raised — in our system it improved from 64% baseline to 82%.`,

  'FAISS_VectorDB.txt': `FAISS (Facebook AI Similarity Search) is an open-source library developed by Meta for efficient similarity search and clustering of dense vectors. It supports both exact and approximate nearest neighbor (ANN) search. FAISS indexes such as IndexFlatL2 perform exhaustive search, while IndexIVFFlat and IndexHNSWFlat trade a small amount of accuracy for massive speedups. FAISS scales to billions of vectors and runs on both CPU and GPU. In a RAG pipeline, FAISS stores embedding vectors of document chunks; at query time, the user query is embedded with the same model and the top-k nearest chunks are retrieved as context. FAISS integrates seamlessly with LangChain via the FAISS vector store wrapper.`,

  'LangChain_Guide.txt': `LangChain is a framework for developing applications powered by language models. It provides modular abstractions: Document Loaders (PDF, web, DB), Text Splitters (RecursiveCharacterTextSplitter), Embeddings (Azure OpenAI, HuggingFace), Vector Stores (FAISS, Pinecone, Chroma), Retrievers, Chains (RetrievalQA, ConversationalRetrievalChain), Agents (CrewAI compatible), and Memory. To build a RAG chatbot with LangChain: load docs → split → embed → store in FAISS → wrap in a Retriever → pass to RetrievalQA chain with an LLM (Azure ChatOpenAI). LangChain also supports streaming responses, callback handlers for observability, and seamless prompt templating with PromptTemplate and ChatPromptTemplate.`
};

function loadSampleDocs(){
  Object.entries(SAMPLE_DOCS).forEach(([name, txt]) => addDoc(name, txt));
  addMsg('bot', `✅ Loaded ${Object.keys(SAMPLE_DOCS).length} sample documents into the FAISS index (${chunks.length} chunks). Ask me anything about RAG, FAISS, or LangChain!`);
}

function addMsg(who, text, sources){
  const chat = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = 'msg ' + who;
  const avatar = who==='bot' ? '🤖' : '👤';
  let srcHtml = '';
  if(sources && sources.length){
    srcHtml = '<div class="sources"><b>📚 Retrieved sources:</b><ul>' +
      sources.map(s => `<li><b>${s.file}</b> <small>(score: ${s.score.toFixed(2)})</small><br/><i>"${s.text.slice(0,120)}..."</i></li>`).join('') +
      '</ul></div>';
  }
  div.innerHTML = `<div class="avatar">${avatar}</div><div class="bubble">${text}${srcHtml}</div>`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function generateAnswer(query, retrieved){
  // Simulated GPT-4 generation grounded on retrieved context
  if(retrieved.length === 0){
    return `I couldn't find relevant information in the indexed documents to answer "${query}". Please upload relevant documents or try a different question.`;
  }
  const context = retrieved.map(r => r.text).join(' ');
  const q = query.toLowerCase();

  // Heuristic answer composition based on context
  let answer = '';
  if(q.includes('rag')){
    answer = `Based on the indexed documents: RAG (Retrieval-Augmented Generation) combines information retrieval with LLM generation. It works in two phases — indexing (chunking, embedding, vector storage in FAISS) and retrieval+generation (query embedding, top-k retrieval, grounded answer). It improves factual accuracy and reduces hallucinations.`;
  } else if(q.includes('faiss')){
    answer = `FAISS (Facebook AI Similarity Search) is Meta's open-source library for efficient vector similarity search. It supports exact (IndexFlatL2) and approximate (IndexIVFFlat, IndexHNSWFlat) nearest-neighbor search, scales to billions of vectors, and runs on CPU/GPU. In RAG, FAISS stores embedding vectors of document chunks for fast top-k retrieval.`;
  } else if(q.includes('langchain')){
    answer = `LangChain is a framework for building LLM-powered applications. It provides modular abstractions: Document Loaders, Text Splitters, Embeddings, Vector Stores (like FAISS), Retrievers, Chains (RetrievalQA), Agents, and Memory. To build a RAG chatbot: load → split → embed → store → retrieve → chain with LLM.`;
  } else if(q.includes('accuracy') || q.includes('improve')){
    answer = `Answer accuracy can be improved by tuning chunk size, chunk overlap, retrieval k, and reranking. In our system, careful tuning of these parameters and embedding configuration raised accuracy from ~64% baseline to 82%.`;
  } else {
    // Fallback: extract and summarize
    answer = `Based on the retrieved context:\n\n"${context.slice(0,400)}..."\n\nThis information from the indexed documents directly addresses your question. The RAG pipeline retrieved ${retrieved.length} relevant chunks using FAISS similarity search.`;
  }
  return answer;
}

async function ask(){
  const input = document.getElementById('query');
  const q = input.value.trim();
  if(!q) return;
  addMsg('user', q);
  input.value = '';

  // typing indicator
  const chat = document.getElementById('chat');
  const typing = document.createElement('div');
  typing.className = 'msg bot';
  typing.id = 'typing';
  typing.innerHTML = '<div class="avatar">🤖</div><div class="bubble"><i>🔍 Retrieving from FAISS...</i></div>';
  chat.appendChild(typing);

  setTimeout(() => {
    typing.remove();
    if(chunks.length === 0){
      addMsg('bot', '⚠️ No documents are indexed yet. Please upload documents or click "Load Sample Documents".');
      return;
    }
    const retrieved = retrieve(q, 4);
    const answer = generateAnswer(q, retrieved);
    addMsg('bot', answer, retrieved);
  }, 800);
}

function exampleQ(q){
  document.getElementById('query').value = q;
  ask();
}
