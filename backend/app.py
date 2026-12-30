"""
Medical Chatbot Backend
Uses: FastAPI + LangChain + Groq API
Run: uvicorn app:app --reload --port 8000
"""

import os, json, uuid, shutil, logging, re
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()  # Load .env values into environment variables

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────────────
GROQ_API_KEY      = os.getenv("GROQ_API_KEY", "")
UPLOAD_DIR        = Path("uploads")
FAISS_DIR         = Path("faiss_index")
LLAMA_STORAGE_DIR = Path("llama_index_storage")
DOCS_META_FILE    = Path("documents_meta.json")
ADMIN_KEY         = os.getenv("ADMIN_KEY", "admin123")

for d in [UPLOAD_DIR, FAISS_DIR, LLAMA_STORAGE_DIR]:
    d.mkdir(exist_ok=True)

# ── Language instructions ───────────────────────────────────────────────────
LANGUAGE_INSTRUCTIONS: Dict[str, str] = {
    "english":   "Respond clearly and concisely in English.",
    "tamil":     "தமிழில் மட்டும் பதிலளிக்கவும். Respond ONLY in Tamil script.",
    "kannada":   "ಕನ್ನಡ ಲಿಪಿಯಲ್ಲಿ ಮಾತ್ರ ಉತ್ತರಿಸಿ. Respond ONLY in Kannada script.",
    "telugu":    "తెలుగు లిపిలో మాత్రమే సమాధానం ఇవ్వండి. Respond ONLY in Telugu script.",
    "malayalam": "മലയാളം ലിപിയിൽ മാത്രം ഉത്തരം നൽകുക. Respond ONLY in Malayalam script.",
}

class ChatRequest(BaseModel):
    question: str
    language: str = "english"
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[str] = []
    language: str

class DeleteDocRequest(BaseModel):
    doc_id: str
    admin_key: str

# ── Session store ────────────────────────────────────────────────────────────
chat_sessions: Dict[str, List[Dict]] = {}

# ── Metadata helpers ─────────────────────────────────────────────────────────
def load_docs_meta() -> List[Dict]:
    if DOCS_META_FILE.exists():
        return json.loads(DOCS_META_FILE.read_text())
    return []

def save_docs_meta(meta: List[Dict]):
    DOCS_META_FILE.write_text(json.dumps(meta, indent=2))

# ── Lazy globals ─────────────────────────────────────────────────────────────
_embeddings = None
_faiss_store = None
_llm = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
    return _embeddings

def get_llm():
    global _llm
    if _llm is None:
        from langchain_groq import ChatGroq
        model_name = os.getenv("GROQ_MODEL", "groq/compound")
        if not GROQ_API_KEY or GROQ_API_KEY.startswith("gsk_") is False:
            logger.warning("GROQ_API_KEY looks missing or invalid; set GROQ_API_KEY in backend/.env")
        _llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name=model_name,
            temperature=0.15,
            max_tokens=200,
            timeout=12,
            model_kwargs={"top_p": 0.92},
        )
    return _llm

def get_faiss_store():
    global _faiss_store
    faiss_file = FAISS_DIR / "index.faiss"
    if _faiss_store is None and faiss_file.exists():
        try:
            from langchain_community.vectorstores import FAISS
            _faiss_store = FAISS.load_local(
                str(FAISS_DIR), get_embeddings(),
                allow_dangerous_deserialization=True,
            )
            logger.info("FAISS index loaded from disk.")
        except Exception as e:
            logger.warning(f"Could not load FAISS: {e}")
    return _faiss_store

def set_faiss_store(store):
    global _faiss_store
    _faiss_store = store

# ── Document ingestion ───────────────────────────────────────────────────────
def load_document(file_path: Path):
    suffix = file_path.suffix.lower()
    try:
        if suffix == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader
            return PyPDFLoader(str(file_path)).load()
        elif suffix == ".txt":
            from langchain_community.document_loaders import TextLoader
            return TextLoader(str(file_path), encoding="utf-8").load()
        elif suffix in (".doc", ".docx"):
            from langchain_community.document_loaders import Docx2txtLoader
            return Docx2txtLoader(str(file_path)).load()
        else:
            from langchain_community.document_loaders import TextLoader
            return TextLoader(str(file_path), encoding="utf-8").load()
    except Exception as e:
        logger.error(f"Error loading {file_path}: {e}")
        return []

def ingest_document(file_path: Path, doc_id: str) -> int:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS

    try:
        docs = load_document(file_path)
        if not docs:
            raise ValueError(f"Could not extract text from document: {file_path.name}")
        logger.info(f"Loaded {len(docs)} documents from {file_path.name}")

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        logger.info(f"Created {len(chunks)} chunks from {file_path.name}")
        
        for c in chunks:
            c.metadata["doc_id"] = doc_id
            c.metadata["source"] = file_path.name

        embeddings = get_embeddings()
        existing = get_faiss_store()

        if existing is None:
            logger.info(f"Creating new FAISS index with {len(chunks)} chunks")
            store = FAISS.from_documents(chunks, embeddings)
        else:
            logger.info(f"Adding {len(chunks)} chunks to existing FAISS index")
            store = existing
            store.add_documents(chunks)

        store.save_local(str(FAISS_DIR))
        set_faiss_store(store)
        logger.info(f"Successfully saved FAISS index to {FAISS_DIR}")
    except Exception as e:
        logger.error(f"Error during document ingestion for {file_path.name}: {e}", exc_info=True)
        raise

    # LlamaIndex ingestion
    try:
        from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage, Settings
        from llama_index.core.node_parser import SentenceSplitter
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.core import SimpleDirectoryReader

        Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        Settings.node_parser  = SentenceSplitter(chunk_size=512, chunk_overlap=64)

        reader  = SimpleDirectoryReader(input_files=[str(file_path)])
        li_docs = reader.load_data()

        idx_path = LLAMA_STORAGE_DIR / "index"
        if idx_path.exists():
            sc    = StorageContext.from_defaults(persist_dir=str(idx_path))
            index = load_index_from_storage(sc)
            for d in li_docs:
                index.insert(d)
        else:
            index = VectorStoreIndex.from_documents(li_docs)

        index.storage_context.persist(persist_dir=str(idx_path))
        logger.info("LlamaIndex updated.")
    except Exception as e:
        logger.warning(f"LlamaIndex ingestion warning (non-fatal): {e}")

    return len(chunks)

# ── RAG query ────────────────────────────────────────────────────────────────
def is_medical_question(question: str) -> bool:
    """Use keyword matching and LLM to determine if the question is medical-related."""
    
    # Comprehensive medical keywords list
    medical_keywords = {
        # General medical terms
        'medicine', 'medical', 'doctor', 'hospital', 'health', 'disease', 'illness',
        'symptom', 'syndrome', 'disorder', 'condition', 'treatment', 'therapy',
        'medication', 'drug', 'vaccine', 'antibiotic', 'steroid', 'antibody',
        
        # Body systems and anatomy
        'heart', 'lung', 'brain', 'liver', 'kidney', 'stomach', 'intestine',
        'muscle', 'bone', 'blood', 'nerve', 'organ', 'gland', 'artery', 'vein',
        'cell', 'tissue', 'skin', 'eye', 'ear', 'nose', 'throat',
        
        # Common diseases and conditions
        'diabetes', 'hypertension', 'cancer', 'covid', 'flu', 'fever', 'cough',
        'asthma', 'arthritis', 'depression', 'anxiety', 'pneumonia', 'infection',
        'inflammation', 'allergy', 'migraine', 'obesity', 'stroke', 'attack',
        'cholesterol', 'pressure', 'hepatitis', 'tb', 'tuberculosis',
        
        # Medical procedures and tests
        'surgery', 'operation', 'injection', 'vaccine', 'immunization',
        'diagnosis', 'test', 'scan', 'xray', 'ultrasound', 'biopsy',
        'blood test', 'ct scan', 'mri', 'endoscopy', 'transplant',
        
        # Health management
        'diet', 'nutrition', 'exercise', 'therapy', 'rehabilitation',
        'manage', 'prevent', 'treat', 'cure', 'recover', 'healing',
    }
    
    # Quick keyword check
    question_lower = question.lower()
    has_medical_keyword = any(keyword in question_lower for keyword in medical_keywords)
    
    if has_medical_keyword:
        logger.info(f"Medical classification - Q: '{question[:60]}' → Keyword match: True")
        return True
    
    # If no keywords match, use LLM as fallback
    llm = get_llm()
    
    # Simpler, more forceful classification prompt
    classification_prompt = f"""Classify this as MEDICAL or NOT.
    
Question: {question}

Respond with ONLY the word MEDICAL or NOT (nothing else):"""
    
    try:
        response = llm.invoke(classification_prompt)
        result = response.content if hasattr(response, "content") else str(response)
        result = result.strip().upper()
        
        logger.info(f"Medical classification - Q: '{question[:60]}' → LLM Response: '{result[:50]}'")
        
        # Check if response contains MEDICAL
        is_medical = "MEDICAL" in result
        logger.info(f"  → Is Medical: {is_medical}")
        
        return is_medical
    except Exception as e:
        logger.error(f"Error in medical question classification: {e}")
        return False


def build_api_answer(question: str, language: str, session_id: str) -> Dict[str, Any]:
    # Check if the question is medical-related using the LLM
    if not is_medical_question(question):
        return {
            "answer": "I can only answer medical questions and health-related guidance. Please ask a medical or symptom-related question.",
            "sources": [],
        }
    lang_instr = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["english"])
    history    = chat_sessions.get(session_id, [])
    
    # Include only the last exchange to reduce token size
    hist_text = ""
    if history:
        last = history[-1]
        # Truncate long messages to keep payload small
        user_msg = last['user'][:80] if len(last['user']) > 80 else last['user']
        bot_msg = last['bot'][:80] if len(last['bot']) > 80 else last['bot']
        hist_text = f"Prev Q: {user_msg}\nPrev A: {bot_msg}\n"

    # Minimal system prompt to reduce tokens
    prompt_parts = [
        f"You are MediBot, a medical assistant. Answer concisely. {lang_instr}",
    ]
    if hist_text:
        prompt_parts.append(hist_text)
    prompt_parts.append(f"Q: {question}")
    prompt_parts.append("A:")
    
    prompt = "\n".join(prompt_parts)

    llm      = get_llm()
    response = llm.invoke(prompt)
    answer   = response.content if hasattr(response, "content") else str(response)

    chat_sessions.setdefault(session_id, []).append({
        "user": question,
        "bot":  answer,
        "timestamp": datetime.now().isoformat(),
    })
    return {"answer": answer, "sources": []}

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="MediBot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ── Public endpoints ─────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    docs = load_docs_meta()
    return {
        "status": "ok",
        "faiss_index": (FAISS_DIR / "index.faiss").exists(),
        "documents_loaded": len(docs),
        "timestamp": datetime.now().isoformat(),
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    session_id = req.session_id or str(uuid.uuid4())
    try:
        result = build_api_answer(req.question, req.language, session_id)
        return ChatResponse(
            answer=result["answer"], session_id=session_id,
            sources=result["sources"], language=req.language,
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(500, f"Error generating response: {e}")

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    return {"session_id": session_id, "history": chat_sessions.get(session_id, [])}

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    chat_sessions.pop(session_id, None)
    return {"message": "Session cleared"}

# ── Admin endpoints ──────────────────────────────────────────────────────────
@app.post("/admin/upload")
async def upload_document(
    file: UploadFile = File(...),
    admin_key: str   = Form(...),
    description: str = Form(""),
):
    if admin_key != ADMIN_KEY:
        raise HTTPException(403, "Invalid admin key")

    allowed = {".pdf", ".txt", ".doc", ".docx"}
    suffix  = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}. Allowed: {', '.join(allowed)}")

    doc_id    = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{doc_id}{suffix}"

    try:
        logger.info(f"Starting upload for file: {file.filename} (ID: {doc_id})")
        
        # Save the file
        with open(save_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info(f"File saved to {save_path} ({len(content)} bytes)")

        # Ingest document
        logger.info(f"Beginning document ingestion for {file.filename}")
        chunks = ingest_document(save_path, doc_id)
        
        # Update metadata
        meta   = load_docs_meta()
        meta.append({
            "id": doc_id, "filename": file.filename,
            "description": description, "chunks": chunks,
            "size_bytes": save_path.stat().st_size,
            "uploaded_at": datetime.now().isoformat(),
        })
        save_docs_meta(meta)
        
        logger.info(f"Successfully ingested {file.filename}: {chunks} chunks created")
        return {"doc_id": doc_id, "filename": file.filename, "chunks_created": chunks, "message": "Ingested successfully"}
    except ValueError as ve:
        logger.error(f"Validation error during upload: {ve}")
        if save_path.exists(): save_path.unlink()
        raise HTTPException(400, str(ve))
    except Exception as e:
        logger.error(f"Unexpected error during upload of {file.filename}: {e}", exc_info=True)
        if save_path.exists(): save_path.unlink()
        raise HTTPException(500, f"Error ingesting file: {str(e)}")

@app.get("/admin/documents")
async def list_documents(admin_key: str):
    if admin_key != ADMIN_KEY: raise HTTPException(403, "Invalid admin key")
    return {"documents": load_docs_meta()}

@app.delete("/admin/document")
async def delete_document(req: DeleteDocRequest):
    if req.admin_key != ADMIN_KEY: raise HTTPException(403, "Invalid admin key")
    meta = load_docs_meta()
    doc  = next((d for d in meta if d["id"] == req.doc_id), None)
    if not doc: raise HTTPException(404, "Document not found")

    for ext in [".pdf", ".txt", ".doc", ".docx"]:
        p = UPLOAD_DIR / f"{req.doc_id}{ext}"
        if p.exists(): p.unlink()

    meta = [d for d in meta if d["id"] != req.doc_id]
    save_docs_meta(meta)

    # Rebuild FAISS
    global _faiss_store
    _faiss_store = None
    shutil.rmtree(FAISS_DIR, ignore_errors=True)
    FAISS_DIR.mkdir(exist_ok=True)
    for d in meta:
        p = UPLOAD_DIR / f"{d['id']}{Path(d['filename']).suffix.lower()}"
        if p.exists():
            try: ingest_document(p, d["id"])
            except Exception as e: logger.warning(f"Re-ingest {d['filename']}: {e}")

    return {"message": f"Deleted '{doc['filename']}' and rebuilt index."}

@app.get("/admin/stats")
async def admin_stats(admin_key: str):
    if admin_key != ADMIN_KEY: raise HTTPException(403, "Invalid admin key")
    docs = load_docs_meta()
    return {
        "total_documents": len(docs),
        "total_chunks": sum(d.get("chunks", 0) for d in docs),
        "total_size_mb": round(sum(d.get("size_bytes", 0) for d in docs) / 1048576, 2),
        "active_sessions": len(chat_sessions),
        "total_messages": sum(len(v) for v in chat_sessions.values()),
        "faiss_index_ready": (FAISS_DIR / "index.faiss").exists(),
        "groq_model": os.getenv("GROQ_MODEL", "groq/compound"),
    }

@app.get("/admin/sessions")
async def admin_sessions(admin_key: str):
    if admin_key != ADMIN_KEY: raise HTTPException(403, "Invalid admin key")
    return {"sessions": [
        {"session_id": sid, "message_count": len(m),
         "last_active": m[-1]["timestamp"] if m else None}
        for sid, m in chat_sessions.items()
    ]}

@app.get("/admin/session/{session_id}")
async def admin_session_detail(session_id: str, admin_key: str):
    if admin_key != ADMIN_KEY: raise HTTPException(403, "Invalid admin key")
    return {"session_id": session_id, "messages": chat_sessions.get(session_id, [])}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)