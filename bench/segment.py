"""Split block recordings into phrases, cutting in the middle of each pause."""
import re, subprocess
from pathlib import Path
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "data/wav16", ROOT / "data/seg"
PAUSE = {"d": 0.5}              # min pause length per block, default 0.9 s
SKIP = {"c": [0], "d": [6]}     # stray "да" before C01, click after D06
MAX_EDGE = 0.6                  # keep at most this much silence on each side

def pauses(path, d):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-af",
                          f"silencedetect=noise=-38dB:d={d}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    s = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    e = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    return list(zip(s, e))

for wav in sorted(SRC.glob("part_*.wav")):
    block = wav.stem.split("_")[1]
    audio, sr = sf.read(wav)
    dur = len(audio) / sr
    p = pauses(wav, PAUSE.get(block, 0.9))
    edges = [0.0] + [x for pair in p for x in pair] + [dur]
    speech = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]
    speech = [x for x in speech if x[1] - x[0] > 0.05]
    speech = [x for i, x in enumerate(speech) if i not in SKIP.get(block, [])]
    out = DST / block
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.wav"):
        f.unlink()
    for i, (a, b) in enumerate(speech):
        lo = speech[i - 1][1] if i else 0.0
        hi = speech[i + 1][0] if i + 1 < len(speech) else dur
        a2, b2 = max((lo + a) / 2, a - MAX_EDGE), min((b + hi) / 2, b + MAX_EDGE)
        sf.write(out / f"{block.upper()}{i + 1:02d}.wav", audio[int(a2 * sr):int(b2 * sr)], sr)
    print(block, len(speech), [f"{a:.1f}-{b:.1f}" for a, b in speech])
