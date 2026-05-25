from fastapi import FastAPI
from backend.api.routes import router

# FASTAPI APP
app = FastAPI(
    title="RAG System API",
    version="1.0.0",
)

# REGISTER ROUTES
app.include_router(router)