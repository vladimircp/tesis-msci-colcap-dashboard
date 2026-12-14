# Portafolio Cuantitativo y Dashboard MSCI COLCAP - Machine Learning & CRISP-ML


[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tesis-msci-colcap-javeriana.streamlit.app/)

🌐 **Acceso Directo al Dashboard en Línea:** [Dashboard MSCI COLCAP - CRISP-ML & IEEE · Streamlit](https://tesis-msci-colcap-javeriana.streamlit.app/)

Este repositorio contiene la plataforma interactiva y el pipeline analítico del trabajo de grado de Maestría en Ciencia de Datos:
**"Predicción de la Dirección de la Tendencia de Precios en Acciones del Índice MSCI COLCAP mediante el Uso de Modelos de Aprendizaje de Máquina Supervisados e Indicadores de Análisis Técnico"**

- **Estudiante**: Vladimir Castillo Pérez
- **Director**: Juan Manuel González Álvarez
- **Institución**: Pontificia Universidad Javeriana Cali - Facultad de Ingeniería y Ciencias

---

## 🚀 Cómo Ejecutar el Dashboard

### Opción 1: En la Nube (Streamlit Community Cloud)
Puedes desplegar esta aplicación directamente y de forma gratuita conectando este repositorio de GitHub con [Streamlit Community Cloud](https://share.streamlit.io):
1. Inicia sesión con tu cuenta de GitHub en [share.streamlit.io](https://share.streamlit.io).
2. Haz clic en **"New app"**.
3. Selecciona este repositorio, rama `main` y en *Main file path* indica: `dashboard.py`.
4. Haz clic en **"Deploy"**.

### Opción 2: En GitHub Codespaces (Directo en el navegador)
1. En la página principal de este repositorio en GitHub, presiona el botón verde **`<> Code`**.
2. Ve a la pestaña **`Codespaces`** y selecciona **`Create codespace on main`**.
3. En la terminal integrada que se abrirá en tu navegador, ejecuta:
   ```bash
   pip install -r requirements.txt
   streamlit run dashboard.py
   ```
4. GitHub abrirá automáticamente una pestaña en tu navegador con el Dashboard ejecutándose en la nube.

### Opción 3: Localmente en tu Computadora
1. Clona el repositorio:
   ```bash
   git clone https://github.com/vladimircp/tesis-msci-colcap-dashboard.git
   cd tesis-msci-colcap-dashboard
   ```
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecuta la aplicación de Streamlit:
   ```bash
   streamlit run dashboard.py
   ```
4. Abre tu navegador en: `http://localhost:8501/`

---

## 📊 Estructura del Proyecto

- `dashboard.py`: punto de entrada (Streamlit Cloud); ejecuta el nuevo dashboard ubicado en `webapp/app.py`.
- `webapp/`: dashboard actual (8 fases: las 7 fases CRISP-ML y la fase VIII de robustez): `app.py` (interfaz), `pipeline.py` (cálculos), `tables.py` / `figures.py` (tablas y figuras de la tesis), `cache_util.py` y `cache/` (resultados precalculados de los 5 emisores).
- `dashboard_v1_respaldo.py`: versión anterior del dashboard (respaldo).
- `requirements.txt`: Lista de dependencias y librerías requeridas.
- `acciones_real.xlsx` (usado por el dashboard) / `acciones.xlsx`: Datasets financieros de cotizaciones de la Bolsa de Valores de Colombia (bvc).
- `requirements.txt`: versiones exactas con las que se reprodujeron los resultados de la tesis; `requirements-dl.txt` añade PyTorch para las redes reales.

---

## 🔬 Análisis complementarios y pruebas de robustez (Sección 6.6 de la tesis)

Respondiendo a las observaciones de los jurados, se añadieron al pipeline los análisis de la Sección 6.6, implementados en
`webapp/robustez.py` y visibles en la fase **VIII. Robustez y Análisis Complementarios** del dashboard:

| Análisis | Resultado guardado |
|---|---|
| IC 95 % del ROC-AUC (bootstrap por bloques), prueba de permutación y corrección de Holm | `auc.csv` |
| Umbral de decisión calibrado en el conjunto de prueba (índice de Youden) | `umbral.csv` |
| Composición de la variable objetivo y reentrenamiento sin jornadas sin variación | `composicion.csv`, `sin_ceros.csv` |
| Redes LSTM, GRU y CNN reales en PyTorch | `redes.csv` |
| Validación walk-forward de ventana expansiva | `walk_forward.csv` |
| Backtesting con ejecución en la apertura t+1 y 4x1000; estrategias aleatorias con igual exposición | `backtest.csv`, `aleatorias.csv` |
| Sensibilidad a la reconstrucción de la apertura y al volumen de control | `sensibilidad.csv` |
| PCA estandarizado frente a PCA de covarianza | `pca.csv` |

Los resultados precalculados están en `webapp/resultados_robustez/` (con `metadatos.json`). Para regenerarlos:

```bash
cd webapp
pip install -r requirements-dl.txt        # incluye PyTorch
python run_robustez.py                    # todo (~1 a 1.5 h en CPU)
python run_robustez.py --sin-redes        # sin redes reales (~20 min)
```

Las semillas son fijas (42 para los modelos y el bootstrap, 7 para las estrategias aleatorias, 42-44 para las redes), por lo que
los resultados coinciden con las tablas del documento. Los scripts originales de estos análisis están en `analisis_complementario/`.
