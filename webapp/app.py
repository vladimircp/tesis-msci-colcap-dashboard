"""
Dashboard MSCI COLCAP · CRISP-ML
Aplicación web que genera TODA la información (tablas y figuras) de la tesis:
"Predicción de la Dirección de la Tendencia de Precios en Acciones del Índice
MSCI COLCAP mediante el Análisis Técnico de Precios de Cierre".

Ejecutar:  streamlit run app.py
"""
import hashlib
import io
import os
import pickle
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

import figures as F
import pipeline as P
import tables as T
from cache_util import run_cached, CACHE

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Dashboard MSCI COLCAP · CRISP-ML", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1180px;}
.cap-t {font-family: 'Times New Roman', serif; font-weight: 700; text-transform: uppercase; text-align:center;
        font-size: 0.95rem; margin: 1.2rem 0 0.4rem 0; color:#0b0b0b;}
.cap-f {font-family: 'Times New Roman', serif; font-style: italic; text-align:center; font-size: 0.9rem;
        color:#52514e; margin: 0.2rem 0 1.6rem 0;}
.kpi {border:1px solid #e6e5e1; border-radius:8px; padding:0.7rem 0.9rem;}
.kpi b {font-size:1.35rem;}
</style>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- datos ----
DATA_CANDIDATES = [HERE / "acciones_real.xlsx", HERE.parent / "acciones_real.xlsx"]


@st.cache_data(show_spinner="Leyendo acciones_real.xlsx ...")
def load_data(path):
    return P.load_raw(str(path))


def _from_bytes(b):
    df = pd.read_excel(io.BytesIO(b))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.drop(columns=[c for c in ["Price"] if c in df.columns])


def caption_t(txt):
    st.markdown(f"<div class='cap-t'>{txt}</div>", unsafe_allow_html=True)


def caption_f(txt):
    st.markdown(f"<div class='cap-f'>{txt}</div>", unsafe_allow_html=True)


def show_fig(fig, key, cap):
    if st.query_params.get("apa"):
        # Modo documento (APA 7): el título va en el texto, no dentro de la imagen
        fig.update_layout(title=None, margin=dict(t=20))
    with st.container(key=f"fig_{key}"):
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False,
                        "toImageButtonOptions": {"format": "png", "scale": 3, "filename": key}})
    caption_f(cap)


def show_table(df, title, key, source):
    caption_t(title)
    with st.container(key=f"tbl_{key}"):
        st.dataframe(df, hide_index=True, use_container_width=True)
    c1, c2 = st.columns([1, 5])
    c1.download_button("CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name=f"{key}.csv", key=f"dl_{key}")
    caption_f(source)


def excel_bytes(sheets: dict):
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return bio.getvalue()


# ------------------------------------------------------------- sidebar -----
qp = st.query_params
st.sidebar.markdown("## Dashboard MSCI COLCAP")
st.sidebar.caption("CRISP-ML(Q) · Pontificia Universidad Javeriana Cali")

up = st.sidebar.file_uploader("Dataset (opcional, mismo formato que acciones_real.xlsx)", type=["xlsx"])
if up is not None:
    raw = _from_bytes(up.getvalue()); data_tag = hashlib.md5(up.getvalue()).hexdigest()
else:
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        st.error("No se encontró acciones_real.xlsx junto a la aplicación. Cárguelo desde el panel lateral.")
        st.stop()
    raw = load_data(path); data_tag = f"{path.stem}-{os.path.getsize(path)}"

symbols = sorted(raw["Symbol"].unique())
names = raw.drop_duplicates("Symbol").set_index("Symbol")["Company"].to_dict()
names.update(P.THESIS_ASSETS)
default_sym = qp.get("asset", "ECOPETROL.CL")
symbol = st.sidebar.selectbox("Emisor", symbols, index=symbols.index(default_sym) if default_sym in symbols else 0,
                              format_func=lambda s: f"{names.get(s, s)} ({s})")

PHASES = ["I. Comprensión del Negocio", "II. Comprensión de los Datos (EDA)", "III. Preparación de los Datos",
          "IV. Modelamiento y PCA", "V. Evaluación y Backtesting", "VI. Monitoreo y Salud del Modelo",
          "VII. Consolidado de los 5 Emisores", "VIII. Robustez y Análisis Complementarios"]
ph_idx = int(qp.get("phase", 1)) - 1
phase = st.sidebar.radio("Fase metodológica", PHASES, index=min(max(ph_idx, 0), len(PHASES) - 1))

with st.sidebar.expander("Parámetros metodológicos", expanded=False):
    d = P.Params()
    start = st.date_input("Fecha inicio", pd.Timestamp(d.start))
    end = st.date_input("Fecha fin", pd.Timestamp(d.end))
    warm = st.number_input("Filas de calentamiento (warm-up)", 0, 200, d.warmup)
    ctrl = st.number_input("Volumen de control (jornadas sin negociación)", 0, 10_000_000, d.control_volume, step=10_000)
    reb = st.checkbox("Reconstruir apertura (Open = Close t−1 si Open = Close)", d.rebuild_open)
    fix = st.checkbox("Sanear velas OHLC incoherentes", d.fix_ohlc)
    trf = st.slider("Entrenamiento (%)", 50, 85, int(d.train_frac * 100)) / 100
    tef = st.slider("Prueba (%)", 5, 25, int(d.test_frac * 100)) / 100
    theta = st.number_input("Umbral θ de alza (%)", 0.0, 2.0, d.theta, 0.05) / 100
    thr = st.slider("Umbral de probabilidad para señal", 0.30, 0.70, d.threshold, 0.01)
    com = st.number_input("Corretaje por transacción (%)", 0.0, 2.0, d.commission * 100, 0.01) / 100
    sl = st.number_input("Stop-loss (%) — 0 desactiva", 0.0, 20.0, 0.0, 0.5) / 100
    tp = st.number_input("Take-profit (%) — 0 desactiva", 0.0, 20.0, 0.0, 0.5) / 100
    rf = st.number_input("Tasa libre de riesgo anual (%) para Sharpe", 0.0, 20.0, 0.0, 0.5) / 100
    nit = st.number_input("Configuraciones por modelo (Random Search)", 1, 12, d.n_iter)
    cv = st.number_input("Pliegues TimeSeriesSplit", 2, 10, d.cv_splits)
p = P.Params(start=str(start), end=str(end), warmup=int(warm), control_volume=int(ctrl), rebuild_open=reb, fix_ohlc=fix,
             train_frac=trf, test_frac=tef, theta=theta, threshold=thr, commission=com, stop_loss=sl, take_profit=tp,
             rf_annual=rf, n_iter=int(nit), cv_splits=int(cv))

name = names.get(symbol, symbol)
_sub = raw[raw.Symbol == symbol]["Date"]
_d0 = max(pd.Timestamp(p.start), _sub.min()); _d1 = min(pd.Timestamp(p.end), _sub.max())
period = f"Datos del {_d0:%d/%m/%Y} al {_d1:%d/%m/%Y}"
SRC_T = f"Fuente: Bolsa de Valores de Colombia (bvc), Yahoo Finance y cálculos de la tesis. {period}."
SRC_F = f"Fuente: Bolsa de Valores de Colombia y Yahoo Finance. {period}."

if phase not in (PHASES[0], PHASES[6], PHASES[7]):
    with st.spinner(f"Ejecutando el pipeline completo para {name} (limpieza → indicadores → Random Search → backtesting)..."):
        R = run_cached(raw, symbol, p, data_tag)
    st.sidebar.download_button(f"⬇ Todas las tablas de {name} (Excel)", excel_bytes(T.all_tables(R)),
                               file_name=f"tablas_{symbol}.xlsx")

# ================================================================ FASES ====
if phase == PHASES[0]:
    st.title("Predicción de la dirección de la tendencia de precios en acciones del MSCI COLCAP")
    st.markdown("""
**Objetivo general.** Desarrollar un modelo predictivo que integre el análisis técnico de precios de cierre para pronosticar
la dirección de la tendencia (alza = 1 / no alza = 0) de acciones del índice MSCI COLCAP.

**Flujo reproducible de la aplicación (CRISP-ML):**
1. *Comprensión de los datos*: cobertura, saneamiento y análisis exploratorio de `acciones_real.xlsx`.
2. *Preparación*: imputación (forward-fill y volumen de control), saneamiento de velas, reconstrucción de la apertura,
   14 señales booleanas candidatas (11 indicadores + 3 patrones de velas), calentamiento de 34 filas y variable objetivo
   `Target_Up = 1{R(t+1) > θ}`.
3. *Auditoría*: correlación de Pearson, VIF, χ² / V de Cramer → 12 variables finales.
4. *Modelamiento*: PCA diagnóstico, partición cronológica 70/15/15 y *Random Search* con `TimeSeriesSplit` para SVM,
   Random Forest, XGBoost y los *proxies* LSTM, GRU y CNN.
5. *Evaluación*: métricas de clasificación, matrices de confusión, curvas ROC y *backtesting* con corretaje.
6. *Monitoreo*: prueba de Kolmogorov-Smirnov y momentos estadísticos (Tabla 9).
""")
    c = st.columns(5)
    for i, (s, n) in enumerate(P.THESIS_ASSETS.items()):
        sub = raw[raw.Symbol == s]
        c[i].markdown(f"<div class='kpi'>{n}<br><b>{len(sub):,}</b> registros<br><small>{s}</small></div>", unsafe_allow_html=True)

elif phase == PHASES[1]:
    st.header(f"II. Comprensión de los datos — {name}")
    L = R["log"]
    k = st.columns(4)
    k[0].metric("Registros brutos", f"{L['registros_brutos']:,}")
    k[1].metric("Jornadas sin negociación", L["jornadas_sin_negociacion"])
    k[2].metric("Aperturas reconstruidas", L["aperturas_reconstruidas"])
    k[3].metric("Registros modelables", f"{L['registros_modelo']:,}")
    show_table(T.t_cleaning([R]), f"Bitácora de saneamiento del dataset ({name})", "cleaning", SRC_T)
    f, c = R["feat"], R["clean"]
    show_fig(F.fig_price_bb(f, name), "price", f"Serie histórica de precios de cierre con canales de volatilidad de las Bandas de Bollinger. {SRC_F}")
    show_fig(F.fig_rsi(f, name), "rsi", f"Serie temporal del indicador RSI de 14 días. {SRC_F}")
    show_fig(F.fig_macd(f, name), "macd", f"Oscilador MACD diario. {SRC_F}")
    show_fig(F.fig_vol(f, name), "vol", f"Evolución temporal de la volatilidad histórica móvil a 20 días. {SRC_F}")
    show_fig(F.fig_drawdown(f, name), "dd", f"Drawdown histórico acumulado. {SRC_F}")
    show_fig(F.fig_corr_cont(f, name), "corrcont", f"Matriz de coeficientes de correlación de Pearson de indicadores continuos. {SRC_F}")
    show_fig(F.fig_hist(f, name), "hist", f"Histograma de frecuencia de retornos diarios frente a la normal teórica. {SRC_F}")
    show_fig(F.fig_candles(f, name), "candles", f"Gráfico de velas japonesas con los patrones Martillo, Envolvente alcista y Estrella de la mañana detectados. {SRC_F}")
    show_table(T.t_desc(R), f"Estadísticas descriptivas de retornos diarios de la acción ({name})", "desc", SRC_T)
    show_table(T.t_counts(R), f"Conteo de frecuencias de señales técnicas y patrones de velas ({name})", "counts", SRC_T)

elif phase == PHASES[2]:
    st.header(f"III. Preparación de los datos — {name}")
    st.caption("Correlaciones, VIF y χ² se calculan sobre el conjunto de entrenamiento para evitar filtración de información.")
    show_fig(F.heatmap(R["corr_all"], f"{name}: correlación de Pearson del espacio booleano (14 candidatas)", height=620),
             "corrbool", f"Matriz de correlaciones lineales de Pearson sobre el espacio de características lógicas. {SRC_F}")
    show_table(T.t_vif(R), f"Factor de inflación de la varianza (VIF) de características ({name})", "vif", SRC_T)
    cv_ = R["cramer"].copy()
    cv_["Chi2"] = cv_["Chi2"].map(lambda v: f"{v:.3f}"); cv_["p"] = cv_["p"].map(lambda v: f"{v:.4f}"); cv_["V"] = cv_["V"].map(lambda v: f"{v:.4f}")
    show_table(cv_.rename(columns={"p": "p-value", "V": "V de Cramer"}), f"Prueba χ² de independencia y V de Cramer frente a Target_Up ({name})", "cramer", SRC_T)

elif phase == PHASES[3]:
    st.header(f"IV. Modelamiento y PCA — {name}")
    show_fig(F.fig_scree(R["pca"], name, p.pca_threshold), "scree", f"Scree Plot de componentes principales y proporción de varianza explicada. {SRC_F}")
    show_table(T.t_loadings(R), f"Matriz de cargas factoriales (loadings) de los cinco primeros componentes ({name})", "loadings", SRC_T)
    hp = pd.DataFrame([{"Modelo": m, "Configuración seleccionada": ", ".join(f"{a}={b}" for a, b in R["models"]["models"][m]["best_params"].items()),
                        "Configuraciones evaluadas": R["models"]["models"][m]["n_configs"],
                        "ROC-AUC CV (TimeSeriesSplit)": f"{R['models']['models'][m]['cv_auc']:.3f}"} for m in P.MODEL_ORDER])
    show_table(hp, f"Hiperparámetros seleccionados por Random Search ({name})", "hyper", SRC_T)

elif phase == PHASES[4]:
    st.header(f"V. Evaluación y backtesting — {name}")
    split = st.radio("Conjunto", ["Validación ex-post", "Prueba", "Entrenamiento"], horizontal=True)
    sk = {"Validación ex-post": "val", "Prueba": "test", "Entrenamiento": "train"}[split]
    st.info(f"Tasa base de alzas en validación: {R['models']['base_rate_val']:.1%} · exactitud del clasificador ingenuo "
            f"(clase mayoritaria): {R['models']['majority_acc_val']:.1%}")
    show_table(T.t_metrics(R, sk), f"Evaluación comparativa de desempeño de los clasificadores — {split} ({name})", f"metrics_{sk}", SRC_T)
    for m in P.MODEL_ORDER:
        show_fig(F.fig_cm(R["models"]["models"][m]["cm"], m, name), f"cm_{m.replace(' ', '_')}",
                 f"Mapa de calor de la matriz de confusión para {m}. {SRC_F}")
    show_fig(F.fig_roc(R["models"], name), "roc", f"Curvas ROC conjuntas en la muestra de validación ex-post. {SRC_F}")
    show_fig(F.fig_backtest(R["bt"], name, p.commission), "bt",
             f"Simulación de retorno neto acumulado descontando corretaje del {p.commission*100:.2f}% por transacción. {SRC_F}")
    show_table(T.t_risk(R), f"Métricas comparativas de riesgo financiero y retorno de carteras ({name})", "risk", SRC_T)

elif phase == PHASES[5]:
    st.header(f"VI. Monitoreo y salud del modelo — {name}")
    ks_p, ks_r = R["drift"]["ks_price"], R["drift"]["ks_ret"]
    c1, c2 = st.columns(2)
    c1.metric("KS sobre precios de cierre", f"{ks_p[0]:.4f}", f"p = {ks_p[1]:.2e}", delta_color="off")
    c2.metric("KS sobre retornos diarios", f"{ks_r[0]:.4f}", f"p = {ks_r[1]:.2e}", delta_color="off")
    show_table(T.t_moments(R), "Análisis de momentos estadísticos comparativos del entorno de monitoreo", "moments", SRC_T)
    if st.button("Reentrenar modelos con la configuración actual (btn-crisp-retrain)"):
        for f_ in CACHE.glob(f"{symbol}_*.pkl"):
            f_.unlink()
        st.rerun()

elif phase == PHASES[6]:
    st.header("VII. Consolidado de los cinco emisores de la tesis")
    prog = st.progress(0.0, "Calculando ...")
    RES = []
    for i, s in enumerate(P.THESIS_ASSETS):
        prog.progress(i / 5, f"Procesando {P.THESIS_ASSETS[s]} ...")
        RES.append(run_cached(raw, s, p, data_tag))
    prog.empty()
    pooled = P.pooled_collinearity(RES, p)
    show_table(T.t_coverage(RES), "Cobertura temporal y volumen de registros por activo", "coverage", SRC_T)
    show_table(T.t_cleaning(RES), "Bitácora de saneamiento por activo", "cleaning_all", SRC_T)
    show_fig(F.fig_split_props(p), "split_props", "Proporción de la partición temporal cronológica del dataset. Fuente: elaboración propia.")
    show_fig(F.fig_split_counts(RES), "split_counts", "Distribución de registros por conjunto analítico y emisor. Fuente: cálculos de la tesis.")
    show_table(T.t_splits(RES), "Rangos de fechas de cada partición", "splits", SRC_T)
    show_fig(F.heatmap(pooled["corr_all"], f"Correlación de Pearson del espacio booleano candidato (14 variables, n = {pooled['n']:,})", height=640),
             "pooled_all", f"Matriz de correlación numérica del espacio booleano candidato, ex ante de la eliminación de variables (conjuntos de entrenamiento de los 5 emisores). {SRC_F}")
    show_fig(F.heatmap(pooled["corr_final"], "Correlación residual tras eliminar Signal_EMA_Cross y Signal_MACD_Cross (12 variables)", height=600),
             "pooled_final", f"Matriz de correlación numérica residual (post-eliminación de variables colineales). {SRC_F}")
    vt = pd.DataFrame({"Variable": P.CANDIDATE_FEATURES,
                       "Filtro": ["EXCLUIDA" if f in P.EXCLUDED_FEATURES else "INCLUIDA" for f in P.CANDIDATE_FEATURES],
                       "VIF inicial (agregado)": [f"{pooled['vif_initial'][f]:.3f}" for f in P.CANDIDATE_FEATURES],
                       "VIF final (agregado)": ["N/A" if f in P.EXCLUDED_FEATURES else f"{pooled['vif_final'][f]:.3f}" for f in P.CANDIDATE_FEATURES]})
    show_table(vt, "Filtro analítico de variables del espacio booleano post auditoría de colinealidad", "vif_pooled", SRC_T)
    show_table(T.t_hyper(RES), "Hiperparámetros seleccionados por Random Search en cada emisor", "hyper_all", SRC_T)
    show_table(T.t_ks(RES), "Análisis de data drift por prueba de Kolmogorov-Smirnov", "ks", SRC_T)
    summ = []
    for r in RES:
        for m in P.MODEL_ORDER:
            v = r["models"]["models"][m]["val"]; b = r["bt"]["table"].loc[m]
            summ.append({"Emisor": r["name"], "Modelo": m, "Exactitud": T.pct(v["Exactitud"]), "ROC-AUC": T.num(v["ROC-AUC"]),
                         "F1": T.pct(v["F1"]), "Retorno neto": T.pct(b["Retorno"]), "Sharpe": T.num(b["Sharpe"], 2),
                         "MDD": T.pct(b["MDD"])})
    show_table(pd.DataFrame(summ), "Resumen de desempeño predictivo y financiero (validación ex-post)", "summary", SRC_T)
    book = {"Cobertura": T.t_coverage(RES), "Saneamiento": T.t_cleaning(RES), "Particiones": T.t_splits(RES),
            "VIF_agregado": vt, "Hiperparametros": T.t_hyper(RES), "KS": T.t_ks(RES), "Resumen": pd.DataFrame(summ)}
    st.download_button("⬇ Libro Excel consolidado", excel_bytes(book), file_name="consolidado_tesis.xlsx")

if phase == PHASES[7]:
    import robustez_view as RV
    RV.render(raw, data_tag, show_table, show_fig, SRC_T)
