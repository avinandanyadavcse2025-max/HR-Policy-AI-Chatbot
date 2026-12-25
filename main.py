
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.upload import router as upload_router
from app.routes.chat import router as chat_router

app = FastAPI(
    title="HR Policy AI Chatbot",
    description="AI-powered HR Policy Question Answering System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(upload_router, prefix="/api", tags=["Document Upload"])
app.include_router(chat_router, prefix="/api", tags=["HR Chat"])


@app.get("/")
def home():
    return {
        "message": "Welcome to HR Policy AI Chatbot!",
        "status": "Backend is running successfully"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
