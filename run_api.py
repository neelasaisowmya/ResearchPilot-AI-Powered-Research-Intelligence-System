"""Optional REST API:  python run_api.py  → http://localhost:8000/docs"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend"))

import uvicorn  # noqa: E402

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  ResearchPilot API docs at  http://localhost:{port}/docs\n")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
