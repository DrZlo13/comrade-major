"""Export GigaAM streaming ONNX (dynamic 160/320/640 ms context) for the server.

Usage: export_model.py OUT_DIR [MODEL]   (MODEL defaults to v4_rnnt)

The export also writes a batched whole-audio encoder that only `infer_onnx` uses; the
server runs full context through the streaming encoder, so that graph is dropped
(about 0.9 GB of FP32 weights less in memory).
"""
import json
import sys
from pathlib import Path

import gigaam

out = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else "v4_rnnt"
stream = gigaam.load_model(name, streaming=True, future_context_ms=320, device="cpu")
prefix = stream.to_onnx(str(out), dynamic_context=True)
for manifest in (out / "streaming.json", out / f"{prefix}.streaming.json"):
    m = json.loads(manifest.read_text())
    whole = m.pop("whole", None)
    manifest.write_text(json.dumps(m, indent=2))
    if whole and (out / whole["file"]).exists():
        (out / whole["file"]).unlink()
print("exported", prefix, sorted(p.name for p in out.iterdir()))
