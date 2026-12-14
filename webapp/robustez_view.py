"""Fase VIII de la aplicación: análisis complementarios y pruebas de robustez (Sección 6.6 de la tesis)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pipeline as P
import tables as T
from figures import BENCH, FONT, GRID, MODEL_COLORS, TEXT2

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultados_robustez"
SRC = ("Fuente: cálculos propios con el pipeline de la aplicación (robustez.py) sobre acciones_real.xlsx. "
       "Validación ex-post del 20/09/2024 al 26/06/2026.")
EMISORES = list(P.THESIS_ASSETS.values())


def _load():
    if not OUT.exists():
        return {}
    return {f.stem: pd.read_csv(f, encoding="utf-8-sig") for f in OUT.glob("*.csv")}


def _rng(a, b, d=3):
    return f"{a:.{d}f} a {b:.{d}f}"


def fig_forest(A):
    fig = go.Figure(); y = 0; ticks, labs = [], []
    for e in EMISORES:
        for m in P.MODEL_ORDER:
            r = A[(A.Emisor == e) & (A.Modelo == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            fig.add_trace(go.Scatter(x=[r.IC_lo, r.IC_hi], y=[y, y], mode="lines", line=dict(color=MODEL_COLORS[m], width=3),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[r.AUC_val], y=[y], mode="markers", marker=dict(color=MODEL_COLORS[m], size=9),
                                     name=m, legendgroup=m, showlegend=e == EMISORES[0],
                                     hovertemplate=f"{e} · {m}<br>ROC-AUC %{{x:.3f}}<br>IC 95% {r.IC_lo:.3f} a {r.IC_hi:.3f}<extra></extra>"))
            ticks.append(y); labs.append(f"{e} · {m}"); y -= 1
        y -= 0.8
    fig.add_vline(x=0.5, line=dict(color=BENCH, dash="dash", width=1.5))
    fig.update_layout(font=FONT | dict(size=14), height=900, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=10, t=30, b=50), legend=dict(orientation="h", y=1.03),
                      xaxis=dict(title="ROC-AUC en validación ex-post e IC del 95 %", gridcolor=GRID, range=[0.38, 0.66]),
                      yaxis=dict(tickvals=ticks, ticktext=labs, gridcolor="white", tickfont=dict(size=11, color=TEXT2)))
    return fig


def render(raw, data_tag, show_table, show_fig, _src):
    st.header("VIII. Robustez y análisis complementarios")
    st.markdown(
        "Pruebas de robustez de la **Sección 6.6** de la tesis, calculadas con el mismo pipeline que reproduce las Tablas de "
        "resultados: incertidumbre del ROC-AUC y comparaciones múltiples, umbral calibrado en el conjunto de prueba, efecto de "
        "las jornadas sin variación, redes LSTM/GRU/CNN reales, walk-forward, ejecución en la apertura con 4x1000, estrategias "
        "aleatorias con igual exposición y sensibilidad a los supuestos de preparación. Los resultados usan los parámetros "
        "metodológicos por defecto (los del documento).")
    R = _load()
    meta = OUT / "metadatos.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        st.caption("Resultados precalculados el " + m.get("fecha", "") + " · " +
                   " · ".join(f"{k} {v}" for k, v in m.items() if k not in ("fecha", "datos")))
    with st.expander("Recalcular los análisis (tarda ~20 minutos sin redes reales)"):
        st.write("Las redes LSTM, GRU y CNN reales requieren PyTorch y alrededor de una hora de CPU; para incluirlas ejecute "
                 "`python run_robustez.py` en la carpeta `webapp`.")
        if st.button("Recalcular sin redes reales"):
            import robustez as RB
            from cache_util import run_cached
            p = P.Params(); log = st.empty()
            base = {s: run_cached(raw, s, p, data_tag) for s in P.THESIS_ASSETS}
            res = RB.run_all(raw, base, p, redes=False, cb=lambda t: log.info(t))
            OUT.mkdir(exist_ok=True)
            for k, df in res.items():
                df.to_csv(OUT / f"{k}.csv", index=False, encoding="utf-8-sig")
            st.rerun()
    if not R:
        st.warning("No hay resultados en `webapp/resultados_robustez/`. Ejecute `python run_robustez.py` o use el botón anterior.")
        return

    # 6.6.2 IC y Holm --------------------------------------------------------------------------------------------
    if "auc" in R:
        A = R["auc"]
        k = st.columns(4)
        k[0].metric("Combinaciones modelo-emisor", len(A))
        k[1].metric("IC 95 % que excluyen 0.5", int((A.IC_lo > 0.5).sum()))
        k[2].metric("p < 0.05 sin corrección", int((A.p_perm < 0.05).sum()))
        k[3].metric("Significativas tras Holm", int((A.p_holm < 0.05).sum()))
        tb = pd.DataFrame({"Emisor": A.Emisor, "Modelo": A.Modelo, "ROC-AUC prueba": A.AUC_test.map(T.num),
                           "ROC-AUC validación": A.AUC_val.map(T.num), "IC 95% (validación)": [_rng(a, b) for a, b in zip(A.IC_lo, A.IC_hi)],
                           "Valor p (permutación)": A.p_perm.map(T.num), "Valor p (Holm)": A.p_holm.map(T.num)})
        show_table(tb, "ROC-AUC en prueba y validación, IC del 95 % y significancia corregida por comparaciones múltiples", "rb_auc", SRC)
        show_fig(fig_forest(A), "rb_forest", f"ROC-AUC en validación ex-post e intervalos de confianza del 95 % (bootstrap por bloques de 10 jornadas). {SRC}")

    # 6.6.3 umbral ------------------------------------------------------------------------------------------------
    if "umbral" in R:
        U = R["umbral"]; U = U[U.Modelo.isin(["SVM", "Random Forest", "XGBoost"])]
        tb = pd.DataFrame({"Emisor": U.Emisor, "Modelo": U.Modelo, "Umbral": U.Umbral.map(T.num), "Exactitud": U.Exactitud.map(T.pct),
                           "Exactitud balanceada": U.BalAcc.map(T.num), "F1": U.F1.map(T.pct), "% días con alza predicha": U.PredAlza.map(lambda v: f"{v:.1f}%"),
                           "Retorno neto": U.Retorno.map(T.pct), "Drawdown máximo": U.MDD.map(T.pct)})
        show_table(tb, "Desempeño en validación con el umbral calibrado en el conjunto de prueba (índice de Youden)", "rb_umbral", SRC)

    # 6.6.4 variable objetivo -------------------------------------------------------------------------------------
    if "composicion" in R:
        C = R["composicion"]
        tb = C.assign(**{c: C[c].map(lambda v: f"{v:.1f}%") for c in ["Alza", "Baja", "Sin_variacion"]}).rename(columns={"Sin_variacion": "Sin variación"})
        show_table(tb, "Composición de la variable objetivo por conjunto y emisor", "rb_comp", SRC)
    if "sin_ceros" in R:
        Z = R["sin_ceros"]
        tb = pd.DataFrame({"Emisor": Z.Emisor, "Modelo": Z.Modelo, "ROC-AUC": Z.AUC_val.map(T.num), "Exactitud": Z.Exactitud.map(T.pct),
                           "Exactitud ingenua": Z.Ingenuo.map(T.pct), "% alza (validación)": Z.TasaAlza.map(T.pct),
                           "% días con alza predicha": Z.PredAlza.map(lambda v: f"{v:.1f}%")})
        show_table(tb, "Resultados en validación al excluir las jornadas sin variación", "rb_sinceros", SRC)

    # 6.6.5 redes reales ------------------------------------------------------------------------------------------
    if "redes" in R:
        D = R["redes"]
        tb = pd.DataFrame({"Emisor": D.Emisor, "Red": D.Red, "ROC-AUC entren.": D.AUC_train.map(T.num), "ROC-AUC prueba": D.AUC_test.map(T.num),
                           "ROC-AUC validación": D.AUC_val.map(T.num), "IC 95%": [_rng(a, b) for a, b in zip(D.IC_lo, D.IC_hi)],
                           "Exactitud validación": D.Acc_val.map(T.pct), "% días con alza predicha": D.PredAlza_val.map(lambda v: f"{v:.1f}%"),
                           "Retorno neto": D.Retorno.map(T.pct)})
        show_table(tb, "Desempeño de las redes LSTM, GRU y CNN reales (PyTorch)", "rb_redes", SRC)

    # 6.6.6 walk-forward ------------------------------------------------------------------------------------------
    if "walk_forward" in R:
        Fw = R["walk_forward"]
        g = Fw.groupby("Modelo").agg(fijo=("AUC_fijo_val", "mean"), wfv=("AUC_wf_val", "mean"), wft=("AUC_wf_total", "mean"),
                                     mn=("AUC_fold_min", "min"), mx=("AUC_fold_max", "max")).reindex(P.MODEL_ORDER).reset_index()
        tb = pd.DataFrame({"Modelo": g.Modelo, "ROC-AUC ventana única (validación)": g.fijo.map(T.num),
                           "ROC-AUC walk-forward (validación)": g.wfv.map(T.num), "ROC-AUC walk-forward (prueba + validación)": g.wft.map(T.num),
                           "Rango por bloque de 110 jornadas": [_rng(a, b) for a, b in zip(g.mn, g.mx)]})
        show_table(tb, "ROC-AUC con ventana única frente a validación walk-forward (promedio de los cinco emisores)", "rb_wf", SRC)

    # 6.6.7 backtesting -------------------------------------------------------------------------------------------
    if "backtest" in R:
        E = R["backtest"]
        tb = pd.DataFrame({"Emisor": E.Emisor, "Estrategia": E.Modelo, "Base (cierre, corretaje)": E.Ret_base.map(T.pct),
                           "Cierre + 4x1000": E.Ret_cierre_gmf.map(T.pct), "Apertura t+1": E.Ret_apertura.map(T.pct),
                           "Apertura t+1 + 4x1000": E.Ret_apertura_gmf.map(T.pct), "Exposición": E.Expo.map(T.pct), "Transacciones": E.Trades})
        show_table(tb, "Retorno neto acumulado bajo supuestos alternativos de ejecución y con el impuesto 4x1000", "rb_bt", SRC)
    if "aleatorias" in R:
        G = R["aleatorias"]
        tb = pd.DataFrame({"Emisor": G.Emisor, "Estrategia": G.Modelo, "Exposición": G.Expo.map(T.pct), "Retorno neto": G.Ret.map(T.pct),
                           "Drawdown máximo": G.MDD.map(T.pct), "Sharpe": G.Sharpe.map(lambda v: T.num(v, 2)),
                           "Valor p Sharpe": G.p_Sharpe.map(T.num), "Valor p drawdown": G.p_MDD.map(T.num)})
        show_table(tb, "Estrategias activas frente a 2,000 estrategias aleatorias con la misma exposición", "rb_aleat", SRC)

    # 6.6.8 sensibilidad y PCA ------------------------------------------------------------------------------------
    if "sensibilidad" in R:
        S = R["sensibilidad"]; b = S[S.Escenario == "Base"].AUC_val.values; rows = []
        for esc in S.Escenario.unique():
            d = S[S.Escenario == esc]; dif = np.abs(d.AUC_val.values - b)
            rows.append({"Escenario": esc, "ROC-AUC medio": T.num(d.AUC_val.mean()), "Rango ROC-AUC": _rng(d.AUC_val.min(), d.AUC_val.max()),
                         "Cambio medio absoluto": T.num(dif.mean()), "Cambio máximo absoluto": T.num(dif.max()),
                         "Patrones de velas antes de 2023": int(d.drop_duplicates("Emisor").Patrones_pre2023.sum())})
        show_table(pd.DataFrame(rows), "Sensibilidad del ROC-AUC a la reconstrucción de la apertura y al volumen de control", "rb_sens", SRC)
    if "pca" in R:
        Q = R["pca"]
        tb = pd.DataFrame({"Emisor": Q.Emisor, "PC1 (covarianza)": Q.PC1_cov.map(lambda v: f"{v:.1f}%"),
                           "5 componentes (covarianza)": Q.PC5_cov.map(lambda v: f"{v:.1f}%"), "PC1 (estandarizado)": Q.PC1_std.map(lambda v: f"{v:.1f}%"),
                           "5 componentes (estandarizado)": Q.PC5_std.map(lambda v: f"{v:.1f}%"), "Componentes para 80 % (estandarizado)": Q.Componentes_80_std})
        show_table(tb, "Varianza explicada por el PCA de covarianza frente al PCA estandarizado", "rb_pca", SRC)
