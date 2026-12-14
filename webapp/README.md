# Webapp de resultados de la tesis — Dashboard MSCI COLCAP (CRISP-ML)

Genera TODAS las tablas y figuras de la tesis a partir de `acciones_real.xlsx`
(colocado en la carpeta superior o en esta misma carpeta).

## Ejecutar
```bash
pip install -r requirements.txt
streamlit run app.py          # http://localhost:8501
```
La primera consulta de cada emisor tarda ~1 minuto (Random Search + backtesting); luego queda en `cache/`.
Precalcular los 5 emisores: `python cache_util.py ../acciones_real.xlsx`.

## Módulos
- `pipeline.py` — cálculos: saneamiento (forward-fill, volumen de control 100,000, velas OHLC, reconstrucción de apertura),
  14 señales booleanas (11 indicadores + 3 patrones de velas), warm-up de 34 filas, Target_Up, VIF, Chi²/V de Cramer, PCA,
  partición 70/15/15, Random Search con TimeSeriesSplit, 6 clasificadores, backtesting con corretaje 0.15%, KS y momentos.
- `tables.py` / `figures.py` — tablas y figuras con el formato del documento.
- `app.py` — interfaz Streamlit (7 fases CRISP-ML; la VII es el consolidado de los 5 emisores y la VIII muestra la robustez).
- `robustez.py` / `run_robustez.py` / `robustez_view.py` — análisis complementarios de la Sección 6.6 (IC y Holm, umbral,
  variable objetivo sin ceros, redes reales en PyTorch, walk-forward, apertura + 4x1000, estrategias aleatorias, sensibilidad, PCA).
  Resultados en `resultados_robustez/`; regenerar con `python run_robustez.py` (`--sin-redes` para omitir PyTorch).
- `capture.py` — con la app en ejecución, guarda en `capturas/` las capturas usadas en el documento
  (`python -m playwright install chromium` la primera vez).

URL útiles: `?asset=PFBCOLOM.CL&phase=5` abre directamente un emisor y una fase.
