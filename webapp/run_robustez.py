"""
Calcula los análisis complementarios de la Sección 6.6 y los guarda en webapp/resultados_robustez/ (CSV).

    python run_robustez.py                       # usa ../acciones_real.xlsx, incluye las redes reales (requiere torch)
    python run_robustez.py ruta.xlsx --sin-redes # omite LSTM/GRU/CNN reales (~20 min en CPU)

Con redes reales el cálculo completo tarda alrededor de 1 a 1.5 horas en una CPU de dos núcleos.
"""
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import pipeline as P
import robustez as RB
from cache_util import run_cached

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultados_robustez"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else next(p for p in [HERE / "acciones_real.xlsx", HERE.parent / "acciones_real.xlsx"] if p.exists())
    redes = "--sin-redes" not in sys.argv
    raw = P.load_raw(str(path)); tag = f"{path.stem}-{os.path.getsize(path)}"; p = P.Params()
    base = {s: run_cached(raw, s, p, tag) for s in P.THESIS_ASSETS}
    res = RB.run_all(raw, base, p, redes=redes)
    OUT.mkdir(exist_ok=True)
    for k, df in res.items():
        df.to_csv(OUT / f"{k}.csv", index=False, encoding="utf-8-sig")
    import numpy, pandas, scipy, sklearn, xgboost
    meta = {"fecha": datetime.now().isoformat(timespec="seconds"), "datos": path.name, "python": platform.python_version(),
            "pandas": pandas.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    try:
        import torch
        meta["torch"] = torch.__version__
    except ImportError:
        pass
    (OUT / "metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Resultados guardados en", OUT)


if __name__ == "__main__":
    main()
