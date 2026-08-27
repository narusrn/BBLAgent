import logging
import os

from fastapi import FastAPI

from api.routes.chat import router

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(title="BBLAgent")
app.include_router(router)
