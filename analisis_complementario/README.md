# Scripts originales de los análisis complementarios

Scripts con los que se calcularon por primera vez las tablas y figuras de la Sección 6.6 de la tesis. Se ejecutan desde una
carpeta que contenga `pipeline.py` (de `webapp/`) y `acciones.xlsx`:

1. `run_base.py` — corre el pipeline de los 5 emisores y guarda `base.pkl` (reproduce las Tablas de resultados).
2. `analysis.py` — IC del ROC-AUC, permutación y Holm, umbral de Youden, composición del objetivo y modelos sin ceros (`R1.pkl`).
3. `analysis2.py` y `wf_fix.py` — PCA estandarizado, backtesting con apertura y 4x1000, estrategias aleatorias, sensibilidad y walk-forward (`R2.pkl`).
4. `dl.py` — redes LSTM, GRU y CNN reales en PyTorch (`R3.pkl`).
5. `figs.py` y `patterns.py` — figuras de la Sección 6.6 y diagramas de velas de las Figuras 1 a 3.

La versión integrada y mantenida de estos cálculos es `webapp/robustez.py` (ejecutable con `webapp/run_robustez.py`).
