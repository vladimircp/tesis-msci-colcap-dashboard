"""Caché en disco de los resultados del pipeline (evita reentrenar en cada visita)."""
import hashlib
import pickle
import sys
from pathlib import Path

import pipeline as P

CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)


def run_cached(raw, symbol, p: P.Params, data_tag: str):
    h = hashlib.md5((symbol + data_tag + repr(p.key())).encode()).hexdigest()[:12]
    f = CACHE / f"{symbol}_{h}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:  # caché de otra versión de pandas/numpy: se recalcula
            f.unlink()
    res = P.run_asset(raw, symbol, p)
    with open(f, "wb") as fh:
        pickle.dump(res, fh)
    return res




if __name__ == "__main__":
    # python cache_util.py ../acciones_real.xlsx  -> precalcula los 5 emisores de la tesis
    import os
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "acciones_real.xlsx")
    raw = P.load_raw(str(path))
    tag = f"{path.stem}-{os.path.getsize(path)}"
    for s in P.THESIS_ASSETS:
        r = run_cached(raw, s, P.Params(), tag)
        print(s, "ok", r["log"]["registros_modelo"])
