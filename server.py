"""Cloud Run entrypoint binding 0.0.0.0 on $PORT with portable libgomp preload."""

import ctypes
import os
from pathlib import Path
import uvicorn

_NATIVE_LIB = Path(__file__).resolve().parent / "vendor" / "_native_libs" / "libgomp.so.1"
if _NATIVE_LIB.exists():
    try:
        ctypes.CDLL(str(_NATIVE_LIB), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run("app.api:app", host="0.0.0.0", port=port)
