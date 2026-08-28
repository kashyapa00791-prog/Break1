import os
import shutil
import uuid
import re
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

from fastapi import (
    FastAPI, HTTPException, Depends, UploadFile, File, 
    Form, Header, status, BackgroundTasks, Request
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Text, DateTime, ForeignKey, Float, Integer
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

from huggingface_hub import InferenceClient
from pypdf import PdfReader
import docx

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("A2Z_AIServer")

HF_TOKEN = os.environ.get("HF_TOKEN", "")
API_SECRET_KEY = os.environ.get("API_SECRET_KEY", "default-secret-key")
UPLOAD_DIR = "uploads"
MAX_FILE_SIZE = 25 * 1024 * 1024

os.makedirs(UPLOAD_DIR, exist_ok=True)

DATABASE_URL = "sqlite:///./a2z_database.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

limiter = Limiter(key_func=get_remote_address)

class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String, primary_key=True, index=True)
    title = Column(String, default="New Chat")
    system_prompt = Column(Text, default="You are a helpful AI Assistant.")
    model_name = Column(String, default="openai/gpt-oss-120b")
    temperature = Column(Float, default=0.7)
    max_tokens = Column(Integer, default=1000)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")

class Message(Base):
    __tablename__ = "messages"

    id = Column(String, primary_key=True, index=True)
    conversation_id = Column(String, ForeignKey("conversations.id"))
    role = Column(String)
    content = Column(Text)
    file_attachment = Column(String, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    conversation = relationship("Conversation", back_populates="messages")

Base.metadata.create_all(bind=engine)

class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    model: Optional[str] = "openai/gpt-oss-120b"
    system_prompt: Optional[str] = "You are a helpful AI assistant."
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 1000
    file_content: Optional[str] = None

class ConversationUpdate(BaseModel):
    title: Optional[str] = None
    system_prompt: Optional[str] = None
    model_name: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None

class MessageUpdate(BaseModel):
    new_content: str

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def verify_auth_token(x_api_key: Optional[str] = Header(None)):
    if API_SECRET_KEY != "default-secret-key" and x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized API Request")
    return True

def sanitize_filename(filename: str) -> str:
    filename = re.sub(r'[^\w\.-]', '_', filename)
    return f"{uuid.uuid4().hex[:8]}_{filename}"

def extract_file_content(file_path: str, filename: str) -> str:
    ext = filename.split('.')[-1].lower()
    try:
        if ext in ['txt', 'md', 'py', 'json', 'csv', 'js', 'html', 'css']:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        elif ext == 'pdf':
            reader = PdfReader(file_path)
            return "\n".join([p.extract_text() or "" for p in reader.pages])
        elif ext in ['doc', 'docx']:
            doc = docx.Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])
        elif ext in ['png', 'jpg', 'jpeg', 'webp']:
            return f"[Uploaded Image File: {filename}]"
        else:
            return f"[Uploaded Unknown Document: {filename}]"
    except Exception as e:
        logger.error(f"Error parsing file {filename}: {e}")
        return f"[Parsing Error: {str(e)}]"

def cleanup_file_background(file_path: str):
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            logger.info(f"Successfully cleaned file: {file_path}")
        except Exception as e:
            logger.error(f"Error removing file {file_path}: {e}")

app = FastAPI(title="A to Z Full Feature AI System Backend", version="3.0")

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.get("/health")
def health_check():
    return {
        "status": "online",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hf_token_configured": bool(HF_TOKEN),
        "database": "SQLite Persistent",
        "max_upload_size_mb": 25
    }

@app.post("/conversations/new")
def create_new_chat(db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    conv_id = str(uuid.uuid4())
    new_chat = Conversation(id=conv_id)
    db.add(new_chat)
    db.commit()
    return {"conversation_id": new_chat.id, "title": new_chat.title}

@app.get("/conversations")
def list_conversations(db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    chats = db.query(Conversation).order_by(Conversation.updated_at.desc()).all()
    return [{
        "id": c.id, "title": c.title, "system_prompt": c.system_prompt,
        "model_name": c.model_name, "temperature": c.temperature,
        "max_tokens": c.max_tokens, "updated_at": c.updated_at.isoformat()
    } for c in chats]

@app.get("/conversations/{conv_id}")
def get_chat_history(conv_id: str, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    chat = db.query(Conversation).filter(Conversation.id == conv_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    msgs = db.query(Message).filter(Message.conversation_id == conv_id).order_by(Message.created_at.asc()).all()
    return {
        "conversation": {
            "id": chat.id, "title": chat.title, "system_prompt": chat.system_prompt,
            "model_name": chat.model_name, "temperature": chat.temperature, "max_tokens": chat.max_tokens
        },
        "messages": [{
            "id": m.id, "role": m.role, "content": m.content,
            "file_attachment": m.file_attachment, "created_at": m.created_at.isoformat()
        } for m in msgs]
    }

@app.patch("/conversations/{conv_id}")
def update_chat_settings(conv_id: str, payload: ConversationUpdate, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    chat = db.query(Conversation).filter(Conversation.id == conv_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    if payload.title is not None: chat.title = payload.title
    if payload.system_prompt is not None: chat.system_prompt = payload.system_prompt
    if payload.model_name is not None: chat.model_name = payload.model_name
    if payload.temperature is not None: chat.temperature = payload.temperature
    if payload.max_tokens is not None: chat.max_tokens = payload.max_tokens
        
    db.commit()
    return {"message": "Settings updated"}

@app.delete("/conversations/{conv_id}")
def delete_chat(conv_id: str, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    chat = db.query(Conversation).filter(Conversation.id == conv_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    db.delete(chat)
    db.commit()
    return {"message": "Deleted"}

@app.delete("/conversations")
def clear_all_chats(db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    db.query(Message).delete()
    db.query(Conversation).delete()
    db.commit()
    return {"message": "All conversations cleared"}

@app.get("/conversations/{conv_id}/export")
def export_chat_data(conv_id: str, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    chat_data = get_chat_history(conv_id, db, authenticated)
    return JSONResponse(content=chat_data, headers={"Content-Disposition": f"attachment; filename=chat_{conv_id}.json"})

@app.put("/messages/{msg_id}")
def edit_message(msg_id: str, payload: MessageUpdate, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    msg = db.query(Message).filter(Message.id == msg_id).first()
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    msg.content = payload.new_content
    db.commit()
    return {"message": "Edited successfully"}

@app.post("/chat")
@limiter.limit("30/minute")
def chat_stream_endpoint(request: Request, payload: ChatRequest, db: Session = Depends(get_db), authenticated: bool = Depends(verify_auth_token)):
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN not set in environment.")

    chat = db.query(Conversation).filter(Conversation.id == payload.conversation_id).first()
    if not chat:
        chat = Conversation(id=payload.conversation_id, model_name=payload.model)
        db.add(chat)
        db.commit()

    final_content = payload.message
    if payload.file_content:
        final_content += f"\n\n--- Attached Document Text ---\n{payload.file_content}"

    user_msg = Message(id=str(uuid.uuid4()), conversation_id=chat.id, role="user", content=final_content)
    db.add(user_msg)

    if chat.title == "New Chat":
        chat.title = payload.message[:30] + ("..." if len(payload.message) > 30 else "")

    db.commit()

    history = db.query(Message).filter(Message.conversation_id == chat.id).order_by(Message.created_at.asc()).all()
    formatted = [{"role": "system", "content": payload.system_prompt or chat.system_prompt}]
    for m in history:
        formatted.append({"role": m.role, "content": m.content})

    def generate_tokens():
        client = InferenceClient(api_key=HF_TOKEN, provider="auto")
        full_response = ""
        try:
            stream = client.chat.completions.create(
                model=payload.model or chat.model_name,
                messages=formatted,
                max_tokens=payload.max_tokens or chat.max_tokens,
                temperature=payload.temperature or chat.temperature,
                stream=True
            )
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    full_response += token
                    yield f"data: {token}\n\n"

            db_session = SessionLocal()
            asst_msg = Message(id=str(uuid.uuid4()), conversation_id=chat.id, role="assistant", content=full_response)
            db_session.add(asst_msg)
            db_session.commit()
            db_session.close()

            yield "data: [DONE]\n\n"

        except Exception as e:
            logger.error(f"HF Error: {str(e)}")
            yield f"data: [ERROR: {str(e)}]\n\n"

    return StreamingResponse(generate_tokens(), media_type="text/event-stream")

@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    authenticated: bool = Depends(verify_auth_token)
):
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File size exceeds max 25 MB limit.")

    safe_name = sanitize_filename(file.filename)
    path = os.path.join(UPLOAD_DIR, safe_name)

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    extracted_text = extract_file_content(path, file.filename)
    background_tasks.add_task(cleanup_file_background, path)

    return {
        "filename": file.filename,
        "size_bytes": file_size,
        "extracted_text": extracted_text
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
