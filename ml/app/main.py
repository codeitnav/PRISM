from fastapi import FastAPI

from app.routes import caption, confidence, decompose, graph, health, retrieve

app = FastAPI(title="PRISM ML Microservice", version="0.1.0")

app.include_router(health.router)
app.include_router(retrieve.router)
app.include_router(caption.router)
app.include_router(decompose.router)
app.include_router(confidence.router)
app.include_router(graph.router)
