"""Export a streaming (dynamic context) ONNX model and an INT8 copy of it.

Usage: onnx_export.py MODEL   -> models/<MODEL>/fp32, models/<MODEL>/int8
"""
import shutil, sys
from pathlib import Path
import gigaam
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
name = sys.argv[1]
fp32, int8 = ROOT / "models" / name / "fp32", ROOT / "models" / name / "int8"
stream = gigaam.load_model(name, streaming=True, future_context_ms=320, device="cpu")
prefix = stream.to_onnx(str(fp32), dynamic_context=True)
print("prefix", prefix)
int8.mkdir(parents=True, exist_ok=True)
for f in fp32.iterdir():
    if f.suffix == ".onnx" and f.stat().st_size > 50 * 2**20:
        quantize_dynamic(str(f), str(int8 / f.name), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    elif f.is_file():
        shutil.copy(f, int8 / f.name)
for d in (fp32, int8):
    print(d, sorted((p.name, p.stat().st_size // 2**20) for p in d.iterdir()))
