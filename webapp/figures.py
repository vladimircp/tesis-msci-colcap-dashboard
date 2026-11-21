"""Figuras Plotly de la aplicación (mismo estilo para la web y para el documento)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pipeline import MODEL_ORDER, CANDIDATE_FEATURES, FINAL_FEATURES

# Paleta categórica validada (orden fijo, nunca cíclico)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLORS = dict(zip(MODEL_ORDER, SERIES))
BENCH = "#52514e"
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
UP, DOWN = "#1baf7a", "#e34948"
DIVERGING = [[0, "#2a78d6"], [0.5, "#f0efec"], [1, "#e34948"]]
SEQ_BLUE = [[0, "#eef4fc"], [1, "#0d3d7a"]]

FONT = dict(family="Times New Roman, Liberation Serif, serif", size=22, color=TEXT)


MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def es_dates(fig, dates):
    """Etiquetas de fecha en español (Plotly usa inglés por defecto)."""
    d = pd.to_datetime(pd.Series(dates)).dropna()
    if d.empty:
        return fig
    d0, d1 = d.min(), d.max()
    span = (d1 - d0).days
    if span > 3 * 365:
        ticks = pd.date_range(f"{d0.year}-01-01", f"{d1.year}-12-31", freq="YS")[:: (1 if span < 8 * 365 else 2)]
        lab = [str(t.year) for t in ticks]
    else:
        ticks = pd.date_range(d0.normalize().replace(day=1), d1, freq="MS" if span <= 200 else "QS")
        lab = [f"{MESES[t.month - 1]} {t.year}" for t in ticks]
    ds = d.sort_values().reset_index(drop=True)
    keep = []
    for t, l in zip(ticks, lab):
        nxt = ds[ds >= t]
        if len(nxt) and (nxt.iloc[0] - t).days < 10 and nxt.iloc[0] <= d1:
            keep.append((nxt.iloc[0], l))
    fig.update_xaxes(tickvals=[t for t, _ in keep], ticktext=[l for _, l in keep])
    return fig


def _base(fig, title=None, height=500, ytitle=None, xtitle="Fecha", legend=True):
    fig.update_layout(
        template="plotly_white", font=FONT, height=height,
        title=dict(text=title, x=0.01, font=dict(size=24)) if title else None,
        margin=dict(l=90, r=30, t=70 if title else 25, b=150 if legend else 70),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", separators=".,",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5, font=dict(size=20)) if legend else None,
        showlegend=legend,
    )
    fig.update_xaxes(title=xtitle, gridcolor=GRID, linecolor=TEXT2, zeroline=False, tickfont=dict(size=20, color=TEXT),
                     title_font=dict(size=22, color=TEXT))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, linecolor=TEXT2, zeroline=False, tickfont=dict(size=20, color=TEXT),
                     title_font=dict(size=22, color=TEXT))
    return fig


# ------------------------------ EDA ---------------------------------------
def fig_price_bb(f, name):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.Date, y=f.BB_High, name="Banda superior (SMA20 + 2σ)", line=dict(color=SERIES[1], width=1)))
    fig.add_trace(go.Scatter(x=f.Date, y=f.BB_Low, name="Banda inferior (SMA20 − 2σ)", line=dict(color=SERIES[1], width=1),
                             fill="tonexty", fillcolor="rgba(235,104,52,0.08)"))
    fig.add_trace(go.Scatter(x=f.Date, y=f.BB_Mid, name="SMA 20", line=dict(color=SERIES[2], width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(x=f.Date, y=f.Close, name="Precio de cierre", line=dict(color=SERIES[0], width=1.6)))
    return es_dates(_base(fig, f"{name}: precio de cierre y Bandas de Bollinger (20, 2)", ytitle="Precio (COP)").update_yaxes(tickformat=",.0f"), f.Date)


def fig_rsi(f, name):
    fig = go.Figure(go.Scatter(x=f.Date, y=f.RSI, name="RSI (14)", line=dict(color=SERIES[0], width=1.1)))
    for y, lab in [(70, "Sobrecompra 70"), (30, "Sobreventa 30")]:
        fig.add_hline(y=y, line=dict(color=TEXT2, width=1, dash="dash"), annotation_text=lab,
                      annotation_position="top left", annotation_font_color=TEXT2)
    fig = _base(fig, f"{name}: Índice de Fuerza Relativa RSI (14)", ytitle="RSI", legend=False)
    fig.update_yaxes(range=[0, 100])
    return es_dates(fig, f.Date)


def fig_macd(f, name):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=f.Date, y=f.MACD_Hist, name="Histograma", marker_color=np.where(f.MACD_Hist >= 0, UP, DOWN), opacity=0.6))
    fig.add_trace(go.Scatter(x=f.Date, y=f.MACD, name="MACD (12, 26)", line=dict(color=SERIES[0], width=1.2)))
    fig.add_trace(go.Scatter(x=f.Date, y=f.MACD_Signal, name="Señal (9)", line=dict(color=SERIES[1], width=1.2)))
    return es_dates(_base(fig, f"{name}: oscilador MACD diario", ytitle="MACD (COP)"), f.Date)


def fig_vol(f, name):
    fig = go.Figure(go.Scatter(x=f.Date, y=f.Volatility_20d, name="Volatilidad 20d", line=dict(color=SERIES[0], width=1.2)))
    return es_dates(_base(fig, f"{name}: volatilidad histórica móvil anualizada (20 días)", ytitle="Volatilidad anualizada (%)", legend=False), f.Date)


def fig_drawdown(f, name):
    fig = go.Figure(go.Scatter(x=f.Date, y=f.Drawdown, name="Drawdown", fill="tozeroy",
                               fillcolor="rgba(227,73,72,0.18)", line=dict(color=DOWN, width=1)))
    i = f.Drawdown.idxmin()
    fig.add_annotation(x=f.Date[i], y=f.Drawdown[i], text=f"Máx. {f.Drawdown[i]:.1f}%", showarrow=True,
                       arrowhead=0, ax=40, ay=20, font=dict(color=TEXT))
    return es_dates(_base(fig, f"{name}: drawdown histórico del precio de cierre", ytitle="Caída desde el máximo (%)", legend=False), f.Date)


def heatmap(corr, title, height=560, fmt=".2f"):
    labels = [c.replace("Signal_", "").replace("Pattern_", "Pat_") for c in corr.columns]
    fig = go.Figure(go.Heatmap(z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=DIVERGING,
                               text=np.vectorize(lambda v: f"{v:{fmt}}")(corr.values), texttemplate="%{text}",
                               textfont=dict(size=16), colorbar=dict(title="r", thickness=14, tickfont=dict(size=18)),
                               hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>"))
    fig = _base(fig, title, height=height, xtitle=None, legend=False)
    fig.update_xaxes(tickangle=-40, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def fig_corr_cont(f, name):
    cols = {"Close": "Cierre", "LogVolume": "ln(Volumen)", "RSI": "RSI", "MACD": "MACD", "ROC10": "ROC10",
            "CCI20": "CCI20", "ATR14": "ATR14", "Volatility_20d": "Vol20d", "Return": "Retorno"}
    c = f[list(cols)].rename(columns=cols).corr()
    return heatmap(c, f"{name}: correlación de Pearson de indicadores continuos", height=520)


def fig_hist(f, name):
    r = f.Return.dropna()
    fig = go.Figure(go.Histogram(x=r, nbinsx=80, name="Retornos", marker=dict(color=SERIES[0], line=dict(color="#fff", width=1)),
                                 histnorm="probability density", opacity=0.85))
    xs = np.linspace(r.min(), r.max(), 400)
    pdf = np.exp(-0.5 * ((xs - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi))
    fig.add_trace(go.Scatter(x=xs, y=pdf, name="Normal teórica (μ, σ)", line=dict(color=SERIES[1], width=2)))
    return _base(fig, f"{name}: distribución de frecuencia de retornos diarios", ytitle="Densidad", xtitle="Retorno diario (%)")


def fig_candles(f, name, n=120):
    w = f.tail(n)
    fig = go.Figure(go.Candlestick(x=w.Date, open=w.Open, high=w.High, low=w.Low, close=w.Close, name="Velas",
                                   increasing_line_color=UP, decreasing_line_color=DOWN))
    marks = [("Pattern_Hammer", "Martillo", "triangle-up", SERIES[0]),
             ("Pattern_Engulfing", "Envolvente alcista", "diamond", SERIES[6]),
             ("Pattern_MorningStar", "Estrella de la mañana", "star", SERIES[3])]
    span = (w.High.max() - w.Low.min())
    for k, (col, lab, sym, colr) in enumerate(marks):
        s = w[w[col] == 1]
        fig.add_trace(go.Scatter(x=s.Date, y=s.Low - span * (0.03 + 0.03 * k), mode="markers", name=f"{lab} ({len(s)})",
                                 marker=dict(symbol=sym, size=12, color=colr, line=dict(color="#fff", width=1))))
    fig = _base(fig, f"{name}: velas japonesas y patrones detectados (últimas {n} sesiones)", ytitle="Precio (COP)").update_yaxes(tickformat=",.0f")
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    return es_dates(fig, w.Date)


# -------------------------- Preparación / PCA -------------------------------
def fig_scree(pca, name, threshold=0.8):
    ev, cum = pca["explained"] * 100, pca["cumulative"] * 100
    lab = [f"PC{i+1}" for i in range(len(ev))]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=lab, y=ev, name="Varianza individual (%)", marker=dict(color=SERIES[0], cornerradius=4),
                         text=[f"{v:.1f}" for v in ev], textposition="outside"))
    fig.add_trace(go.Scatter(x=lab, y=cum, name="Varianza acumulada (%)", mode="lines+markers",
                             line=dict(color=SERIES[1], width=2), marker=dict(size=8)))
    fig.add_hline(y=threshold * 100, line=dict(color=TEXT2, dash="dash", width=1),
                  annotation_text=f"Umbral {threshold*100:.0f}% → k = {pca['k']}", annotation_position="bottom right")
    fig = _base(fig, f"{name}: Scree Plot del Análisis de Componentes Principales", ytitle="Varianza explicada (%)", xtitle="Componente principal")
    fig.update_yaxes(range=[0, 105])
    return fig


def fig_cm(cm, model, name):
    tot = cm.sum()
    txt = [[f"TN = {cm[0,0]}<br>{cm[0,0]/tot:.1%}", f"FP = {cm[0,1]}<br>{cm[0,1]/tot:.1%}"],
           [f"FN = {cm[1,0]}<br>{cm[1,0]/tot:.1%}", f"TP = {cm[1,1]}<br>{cm[1,1]/tot:.1%}"]]
    xs = ["Predicción: No alza (0)", "Predicción: Alza (1)"]
    ys = ["Real: No alza (0)", "Real: Alza (1)"]
    fig = go.Figure(go.Heatmap(z=cm, x=xs, y=ys, colorscale=SEQ_BLUE, showscale=False, zmin=0,
                               hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    for i in range(2):
        for j in range(2):
            fig.add_annotation(x=xs[j], y=ys[i], text=txt[i][j], showarrow=False,
                               font=dict(size=24, color="#ffffff" if cm[i, j] > cm.max() * 0.55 else TEXT))
    fig = _base(fig, f"{name} · {model}: matriz de confusión (validación ex-post)", height=360, xtitle=None, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(margin=dict(l=150, r=30, t=60, b=40))
    return fig


def fig_roc(models, name):
    fig = go.Figure()
    for m in MODEL_ORDER:
        r = models["models"][m]
        if "roc" not in r:
            continue
        fpr, tpr = r["roc"]
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{m} (AUC = {r['val']['ROC-AUC']:.3f})",
                                 line=dict(color=MODEL_COLORS[m], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Clasificador aleatorio (0.500)", line=dict(color=BENCH, dash="dash", width=1)))
    fig = _base(fig, f"{name}: curvas ROC en la muestra de validación ex-post", height=520,
                ytitle="Tasa de verdaderos positivos (TPR)", xtitle="Tasa de falsos positivos (FPR)")
    fig.update_layout(hovermode="closest", height=680, margin=dict(b=220), legend=dict(y=-0.16))
    fig.update_xaxes(range=[0, 1]); fig.update_yaxes(range=[0, 1.01])
    return fig


def fig_backtest(bt, name, commission):
    fig = go.Figure()
    for k, curve in bt["curves"].items():
        is_b = k.startswith("Benchmark")
        fig.add_trace(go.Scatter(x=bt["dates"], y=curve * 100,
                                 name="Estrategia pasiva (comprar y mantener)" if is_b else f"Estrategia {k}",
                                 line=dict(color=BENCH if is_b else MODEL_COLORS[k], width=2.6 if is_b else 1.6),
                                 opacity=0.75 if is_b else 1))
    fig.add_hline(y=0, line=dict(color=TEXT2, width=1))
    fig = _base(fig, f"{name}: retorno neto acumulado (corretaje {commission*100:.2f}% por transacción)",
                ytitle="Retorno acumulado (%)", height=640)
    fig.update_layout(margin=dict(b=200), legend=dict(y=-0.16))
    return es_dates(fig, bt["dates"])


# ------------------------------ Consolidados --------------------------------
def fig_split_props(p):
    parts = [("Entrenamiento", p.train_frac, SERIES[0]), ("Prueba", p.test_frac, SERIES[1]),
             ("Validación ex-post", 1 - p.train_frac - p.test_frac, SERIES[2])]
    fig = go.Figure()
    for lab, v, c in parts:
        fig.add_trace(go.Bar(y=["Serie cronológica"], x=[v * 100], name=f"{lab} ({v*100:.0f}%)", orientation="h",
                             marker=dict(color=c, line=dict(color="#fff", width=2)), text=f"{lab}<br>{v*100:.0f}%",
                             textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color="#fff", size=22)))
    fig = _base(fig, "Partición temporal cronológica del dataset (sin remuestreo aleatorio)", height=280,
                xtitle="Proporción de registros (%) — el tiempo avanza de izquierda a derecha", legend=False)
    fig.update_layout(barmode="stack", hovermode="closest")
    fig.update_xaxes(range=[0, 100]); fig.update_yaxes(showticklabels=False)
    return fig


def fig_split_counts(results):
    names = [r["name"] for r in results]
    fig = go.Figure()
    for lab, key, c in [("Entrenamiento", "train", SERIES[0]), ("Prueba", "test", SERIES[1]), ("Validación ex-post", "val", SERIES[2])]:
        vals = [r["log"][key] for r in results]
        fig.add_trace(go.Bar(x=names, y=vals, name=lab, marker=dict(color=c, cornerradius=4),
                             text=vals, textposition="outside"))
    fig = _base(fig, "Registros por conjunto analítico y emisor", ytitle="Número de registros", xtitle=None, height=430)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, hovermode="closest")
    return fig
