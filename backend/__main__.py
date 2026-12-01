"""``python -m backend`` entry point: runs uvicorn on the FastAPI app."""
import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "backend.app.main:app",
        host=os.environ.get("RKA_HOST", "0.0.0.0"),
        port=int(os.environ.get("RKA_PORT", "8000")),
        reload=os.environ.get("RKA_RELOAD", "") == "1",
    )


if __name__ == "__main__":
    main()
