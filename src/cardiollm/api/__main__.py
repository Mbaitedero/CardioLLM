"""Run the API server:  python -m cardiollm.api"""

import uvicorn

from ..config import settings

if __name__ == "__main__":
    uvicorn.run("cardiollm.api.main:app", host=settings.api_host, port=settings.api_port)
