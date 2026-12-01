"""ASGI entry point: `uvicorn main:app`."""
from app.factory import create_app

app = create_app()
