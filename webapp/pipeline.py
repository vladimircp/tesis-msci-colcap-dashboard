"""
Pipeline analítico de la tesis:
"Predicción de la Dirección de la Tendencia de Precios en Acciones del Índice
MSCI COLCAP mediante el Análisis Técnico de Precios de Cierre".

Este módulo no depende de Streamlit: concentra TODOS los cálculos que soportan
las tablas y figuras del documento (limpieza, indicadores, patrones de velas,
auditoría de colinealidad, PCA, modelamiento, backtesting y monitoreo).
La aplicación web (app.py) solo presenta lo que aquí se calcula.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_XGB = False

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Catálogo de emisores
# ---------------------------------------------------------------------------
THESIS_ASSETS = {
    "ECOPETROL.CL": "Ecopetrol",
    "PFBCOLOM.CL": "Bancolombia",
    "GRUPOSURA.CL": "Grupo SURA",
    "ISA.CL": "ISA",
    "NUTRESA.CL": "Grupo Nutresa",
}

# 14 variables candidatas (Tabla 4) y 12 finales tras la auditoría (Tabla 5)
CANDIDATE_FEATURES = [
    "Signal_SMA_Cross", "Signal_EMA_Cross", "Signal_RSI_Oversold",
    "Signal_MACD_Bullish", "Signal_MACD_Cross", "Signal_Bollinger_Low",
    "Signal_ROC_Positive", "Signal_Stochastic_Bullish", "Signal_AD_Line",
    "Signal_EFI_Positive", "Signal_CCI_Oversold", "Pattern_Hammer",
    "Pattern_Engulfing", "Pattern_MorningStar",
]
EXCLUDED_FEATURES = ["Signal_EMA_Cross", "Signal_MACD_Cross"]
FINAL_FEATURES = [f for f in CANDIDATE_FEATURES if f not in EXCLUDED_FEATURES]

MODEL_ORDER = ["SVM", "Random Forest", "LSTM Proxy", "GRU Proxy", "CNN Proxy", "XGBoost"]


@dataclass
class Params:
    """Parámetros metodológicos (valores por defecto = Capítulo 5 de la tesis)."""
    start: str = "2015-01-01"
    end: str = "2026-06-30"
    control_volume: int = 100_000      # volumen de control para jornadas sin negociación
    fix_ohlc: bool = True              # saneamiento de velas físicamente imposibles
    rebuild_open: bool = True          # Open == Close artificial -> Open = Close(t-1)
    warmup: int = 34                   # filas de calentamiento (EMA26 + EMA9 del MACD)
    train_frac: float = 0.70
    test_frac: float = 0.15            # validación = 1 - train - test
    theta: float = 0.0                 # umbral del retorno para la clase alza (eq. 27)
    commission: float = 0.0015         # 0.15 % por transacción (entrada o salida)
    stop_loss: float = 0.0             # 0 = desactivado
    take_profit: float = 0.0           # 0 = desactivado
    rf_annual: float = 0.0             # tasa libre de riesgo para Sharpe
    n_iter: int = 10                   # configuraciones por modelo en Random Search
    cv_splits: int = 5                 # pliegues TimeSeriesSplit
    lstm_window: int = 10              # ventana temporal del proxy LSTM (memoria larga)
    gru_window: int = 5                # ventana temporal del proxy GRU
    cnn_window: int = 10               # velas de la "imagen" del proxy CNN
    threshold: float = 0.5             # umbral de probabilidad para emitir señal de alza
    pca_threshold: float = 0.80        # varianza acumulada objetivo
    seed: int = 42

    def key(self):
        return tuple(sorted(asdict(self).items()))


# ---------------------------------------------------------------------------
# 1. Carga y saneamiento (Sección 5.3.1)
# ---------------------------------------------------------------------------
def load_raw(path: str) -> pd.DataFrame:
    if str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Symbol"] = df["Symbol"].astype(str)
    df["Company"] = df["Company"].astype(str)
    return df.drop(columns=[c for c in ["Price"] if c in df.columns])


def clean_asset(raw: pd.DataFrame, symbol: str, p: Params):
    """Aplica las rutinas de preparación de la metodología y devuelve un log."""
    d = raw[raw["Symbol"] == symbol].copy()
    d = d[(d["Date"] >= pd.Timestamp(p.start)) & (d["Date"] <= pd.Timestamp(p.end))]
    d = d.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    log = {"registros_brutos": int(len(d)),
           "fecha_inicio": d["Date"].min().date().isoformat(),
           "fecha_fin": d["Date"].max().date().isoformat()}

    px_cols = ["Open", "High", "Low", "Close"]
    # (a) valores nulos -> forward-fill (sin mirar al futuro)
    nulls = int(d[px_cols + ["Volume"]].isna().any(axis=1).sum())
    # (b) anomalías físicas: precios <= 0 o volumen < 0 -> último valor válido
    for c in px_cols:
        d.loc[d[c] <= 0, c] = np.nan
    neg_vol = int((d["Volume"] < 0).sum())
    d.loc[d["Volume"] < 0, "Volume"] = np.nan
    anomalies = int(d[px_cols].isna().any(axis=1).sum()) - nulls + neg_vol
    d[px_cols] = d[px_cols].ffill().bfill()
    # (c) jornadas sin negociación (festivos / vacíos de la API): volumen 0 o nulo
    no_trade = (d["Volume"].isna()) | (d["Volume"] == 0)
    log["jornadas_sin_negociacion"] = int(no_trade.sum())
    d["NoTrade"] = no_trade.astype(int)
    d.loc[no_trade, "Volume"] = p.control_volume
    # (d) coherencia OHLC de la fuente: High >= max(O,C), Low <= min(O,C)
    bad = (d["High"] < d[["Open", "Close"]].max(axis=1)) | (d["Low"] > d[["Open", "Close"]].min(axis=1))
    log["velas_incoherentes"] = int(bad.sum())
    if p.fix_ohlc:
        d["High"] = d[px_cols].max(axis=1)
        d["Low"] = d[px_cols].min(axis=1)
    # (e) reconstrucción de la apertura: la fuente reporta Open == Close (cuerpo nulo
    #     artificial) en la mayoría de jornadas 2015-2022; se imputa
    #     Open_t = Close_{t-1} acotado al rango [Low_t, High_t] de la jornada
    flat = (d["Open"] == d["Close"]) & (d["NoTrade"] == 0) & (d["High"] != d["Low"])
    flat.iloc[0] = False
    log["aperturas_reconstruidas"] = int(flat.sum()) if p.rebuild_open else 0
    if p.rebuild_open:
        prev_c = d["Close"].shift(1)
        d.loc[flat, "Open"] = prev_c[flat].clip(lower=d.loc[flat, "Low"], upper=d.loc[flat, "High"])
    log["nulos_imputados"] = nulls
    log["anomalias_corregidas"] = max(int(anomalies), 0)
    # (f) retornos simples (%) y volumen logarítmico
    d["Return"] = d["Close"].pct_change() * 100
    d["LogVolume"] = np.log(d["Volume"])
    return d, log


# ---------------------------------------------------------------------------
# 2. Indicadores técnicos y patrones de velas (Sección 4.1.3 / Tabla 4)
# ---------------------------------------------------------------------------
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def compute_features(d: pd.DataFrame, p: Params) -> pd.DataFrame:
    f = d.copy()
    o, h, l, c, v = f["Open"], f["High"], f["Low"], f["Close"], f["Volume"]

    # Medias móviles (eq. 1-3)
    f["SMA20"] = c.rolling(20).mean()
    f["EMA10"] = c.ewm(span=10, adjust=False).mean()
    # RSI de Wilder (eq. 4-5)
    delta = c.diff()
    rs = _wilder(delta.clip(lower=0), 14) / _wilder(-delta.clip(upper=0), 14)
    f["RSI"] = 100 - 100 / (1 + rs)
    f.loc[_wilder(-delta.clip(upper=0), 14) == 0, "RSI"] = 100
    # MACD (eq. 6-7)
    f["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["MACD_Signal"] = f["MACD"].ewm(span=9, adjust=False).mean()
    f["MACD_Hist"] = f["MACD"] - f["MACD_Signal"]
    # Bollinger (eq. 8-9)
    sd20 = c.rolling(20).std()
    f["BB_Mid"] = f["SMA20"]
    f["BB_High"] = f["SMA20"] + 2 * sd20
    f["BB_Low"] = f["SMA20"] - 2 * sd20
    # ROC 10 (eq. 10)
    f["ROC10"] = c.pct_change(10) * 100
    # Estocástico (eq. 11-12)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    f["StochK"] = (c - ll) / (hh - ll).replace(0, np.nan) * 100
    f["StochD"] = f["StochK"].rolling(3).mean()
    # Línea de Acumulación/Distribución
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    f["AD"] = (mfm.fillna(0) * v).cumsum()
    f["AD_MA10"] = f["AD"].rolling(10).mean()
    # Elder Force Index (13)
    f["EFI13"] = (c.diff() * v).ewm(span=13, adjust=False).mean()
    # CCI (20)
    tp = (h + l + c) / 3
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    f["CCI20"] = (tp - tp.rolling(20).mean()) / (0.015 * mad.replace(0, np.nan))
    # Volatilidad / riesgo para EDA
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["ATR14"] = _wilder(tr, 14)
    f["Volatility_20d"] = f["Return"].rolling(20).std() * np.sqrt(252)
    f["Drawdown"] = (c / c.cummax() - 1) * 100

    # ---------------- Señales booleanas (Tabla 4) ----------------
    f["Signal_SMA_Cross"] = (c > f["SMA20"]).astype(int)
    f["Signal_EMA_Cross"] = (c > f["EMA10"]).astype(int)
    f["Signal_RSI_Oversold"] = (f["RSI"] < 30).astype(int)
    f["Signal_MACD_Bullish"] = (f["MACD"] > f["MACD_Signal"]).astype(int)
    f["Signal_MACD_Cross"] = ((f["MACD"] > f["MACD_Signal"]) &
                              (f["MACD"].shift() <= f["MACD_Signal"].shift())).astype(int)
    f["Signal_Bollinger_Low"] = (c <= f["BB_Low"]).astype(int)
    f["Signal_ROC_Positive"] = (f["ROC10"] > 0).astype(int)
    f["Signal_Stochastic_Bullish"] = ((f["StochK"] > f["StochD"]) &
                                      (f["StochK"].shift() <= f["StochD"].shift()) &
                                      (f["StochK"] < 20)).astype(int)
    f["Signal_AD_Line"] = (f["AD"] > f["AD_MA10"]).astype(int)
    f["Signal_EFI_Positive"] = (f["EFI13"] > 0).astype(int)
    f["Signal_CCI_Oversold"] = (f["CCI20"] < -100).astype(int)

    # ---------------- Patrones de velas japonesas ----------------
    body = (c - o).abs()
    rng = (h - l)
    lower = np.minimum(o, c) - l
    upper = h - np.maximum(o, c)
    downtrend = c.shift(1) < c.shift(6)  # cierre previo inferior al de 5 sesiones antes
    # (a) Martillo: sombra inferior >= 2 x cuerpo real, sombra superior <= cuerpo,
    #     cuerpo no nulo y al final de un tramo bajista
    f["Pattern_Hammer"] = ((rng > 0) & (body > 0) & (lower >= 2 * body) &
                           (upper <= body) & downtrend).astype(int)
    # (b) Envolvente alcista: vela roja previa cuyo cuerpo es engullido por una verde
    prev_o, prev_c = o.shift(1), c.shift(1)
    f["Pattern_Engulfing"] = ((prev_c < prev_o) & (c > o) & (o <= prev_c) & (c >= prev_o) &
                              (body > (prev_c - prev_o).abs())).astype(int)
    # (c) Estrella de la mañana: vela bajista amplia, vela de indecisión que abre/
    #     cierra por debajo del cierre anterior y vela alcista que recupera más de la
    #     mitad del cuerpo de la primera
    o2, c2, o1, c1 = o.shift(2), c.shift(2), o.shift(1), c.shift(1)
    body2, body1 = (c2 - o2).abs(), (c1 - o1).abs()
    avg_body = body.rolling(10).mean().shift(3)
    f["Pattern_MorningStar"] = ((c2 < o2) & (body2 >= avg_body) &
                                (body1 <= 0.5 * body2) & (np.maximum(o1, c1) <= c2) &
                                (c > o) & (c > (o2 + c2) / 2)).astype(int)

    # ---------------- Variable objetivo (eq. 27) ----------------
    f["Ret_next"] = f["Return"].shift(-1)                 # retorno t -> t+1 (%)
    f["Target_Up"] = (f["Ret_next"] > p.theta * 100).astype(int)

    # Calentamiento de indicadores y última fila sin objetivo
    f = f.iloc[p.warmup:].copy()
    f = f[f["Ret_next"].notna()].reset_index(drop=True)
    return f


def split_indices(n: int, p: Params):
    tr = int(n * p.train_frac)
    te = int(n * (p.train_frac + p.test_frac))
    return tr, te


# ---------------------------------------------------------------------------
# 3. Estadística descriptiva, VIF, correlaciones, PCA
# ---------------------------------------------------------------------------
def describe_returns(r: pd.Series) -> dict:
    r = r.dropna()
    jb = stats.jarque_bera(r)
    sw = stats.shapiro(r.sample(min(1500, len(r)), random_state=42)) if len(r) > 3 else (np.nan, np.nan)
    return {"n": int(len(r)), "mean": r.mean(), "std": r.std(), "skew": stats.skew(r),
            "kurt": stats.kurtosis(r), "jb": jb.statistic, "jb_p": jb.pvalue,
            "sw": sw[0], "sw_p": sw[1], "min": r.min(), "max": r.max()}


def vif(X: pd.DataFrame) -> pd.Series:
    """VIF con intercepto: VIF_j = 1/(1-R²_j) (regresión de X_j sobre las demás)."""
    X = X.loc[:, X.std() > 0]
    out = {}
    A = X.values.astype(float)
    for j, col in enumerate(X.columns):
        y = A[:, j]
        Z = np.column_stack([np.ones(len(A)), np.delete(A, j, axis=1)])
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
        resid = y - Z @ beta
        r2 = 1 - resid.var() / y.var()
        out[col] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


def cramers_v_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        ct = pd.crosstab(X[col], y)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            rows.append({"Variable": col, "Chi2": np.nan, "p": np.nan, "V": np.nan})
            continue
        chi2, pv, _, _ = stats.chi2_contingency(ct, correction=False)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"Variable": col, "Chi2": chi2, "p": pv, "V": v})
    return pd.DataFrame(rows)


def run_pca(X: pd.DataFrame, threshold: float):
    pca = PCA().fit(X.values.astype(float))
    ev = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    k = int(np.searchsorted(cum, threshold) + 1)
    load = pd.DataFrame(pca.components_.T, index=X.columns,
                        columns=[f"PC{i+1}" for i in range(len(ev))])
    # Orientación determinística: la mayor carga absoluta de cada PC positiva
    for col in load.columns:
        if load[col].iloc[load[col].abs().argmax()] < 0:
            load[col] *= -1
    return {"explained": ev, "cumulative": cum, "k": k, "loadings": load}


# ---------------------------------------------------------------------------
# 4. Modelamiento (Sección 5.4 / Tabla 6)
# ---------------------------------------------------------------------------
def candle_image(feat: pd.DataFrame, w: int) -> np.ndarray:
    """Representación geométrica de las últimas w velas (entrada del proxy CNN):
    Open, High, Low y Close de cada vela normalizados por el cierre de t (en %),
    equivalente a 'rasterizar' el gráfico de velas en una matriz 4 x w."""
    c = feat["Close"]
    cols = []
    for k in range(w):
        for col in ["Open", "High", "Low", "Close"]:
            cols.append(((feat[col].shift(k) / c - 1) * 100).fillna(0).values)
    return np.column_stack(cols)


def lagged_matrix(X: pd.DataFrame, w: int) -> np.ndarray:
    """Ventana deslizante [t-w+1 ... t] de las 12 señales (entrada de los proxies
    secuenciales LSTM/GRU y del proxy convolucional, que la trata como una
    'imagen' 12 x w de señales)."""
    A = X.values.astype(float)
    mats = [np.vstack([np.zeros((k, A.shape[1])), A[:len(A) - k]]) for k in range(w)]
    return np.hstack(mats)


def search_spaces(seed: int):
    spaces = {
        "SVM": (SVC(probability=True, random_state=seed),
                {"C": [0.1, 1.0, 5.0, 10.0], "kernel": ["rbf", "linear", "sigmoid"]}),
        "Random Forest": (RandomForestClassifier(random_state=seed, n_jobs=-1),
                          {"n_estimators": [20, 50, 100], "max_depth": [4, 7, 10]}),
        "LSTM Proxy": (MLPClassifier(solver="adam", max_iter=500, random_state=seed),
                       {"hidden_layer_sizes": [(16,), (32,)], "activation": ["tanh", "relu"]}),
        "GRU Proxy": (MLPClassifier(solver="adam", max_iter=500, random_state=seed),
                      {"hidden_layer_sizes": [(12,), (24,)], "activation": ["tanh", "relu"]}),
        "CNN Proxy": (MLPClassifier(solver="adam", max_iter=500, random_state=seed),
                      {"hidden_layer_sizes": [(24,), (48,)], "activation": ["tanh", "relu"]}),
    }
    if HAS_XGB:
        spaces["XGBoost"] = (XGBClassifier(max_depth=3, eval_metric="logloss", random_state=seed,
                                           n_jobs=1, verbosity=0),
                             {"learning_rate": [0.05, 0.1, 0.2], "n_estimators": [20, 50, 100]})
    else:  # pragma: no cover
        spaces["XGBoost"] = (GradientBoostingClassifier(max_depth=3, random_state=seed),
                             {"learning_rate": [0.05, 0.1, 0.2], "n_estimators": [20, 50, 100]})
    return spaces


def _metrics(y, pred, prob):
    try:
        auc = roc_auc_score(y, prob)
    except ValueError:
        auc = np.nan
    return {"Exactitud": accuracy_score(y, pred),
            "Precisión": precision_score(y, pred, zero_division=0),
            "Sensibilidad": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": auc,
            "MAE": mean_absolute_error(y, prob),
            "RMSE": float(np.sqrt(mean_squared_error(y, prob))),
            "Pred_Alza_%": float(np.mean(pred) * 100)}


def train_models(feat: pd.DataFrame, p: Params):
    X = feat[FINAL_FEATURES]
    y = feat["Target_Up"].values
    n = len(feat)
    tr, te = split_indices(n, p)
    inputs = {"LSTM Proxy": lagged_matrix(X, p.lstm_window),
              "GRU Proxy": lagged_matrix(X, p.gru_window),
              "CNN Proxy": candle_image(feat, p.cnn_window)}
    tscv = TimeSeriesSplit(n_splits=p.cv_splits)
    out = {"models": {}, "split": (tr, te, n)}
    for name, (est, grid) in search_spaces(p.seed).items():
        Xm = inputs.get(name, X.values.astype(float))
        n_grid = int(np.prod([len(v) for v in grid.values()]))
        rs = RandomizedSearchCV(est, grid, n_iter=min(p.n_iter, n_grid), scoring="roc_auc",
                                cv=tscv, random_state=p.seed, n_jobs=1, refit=True)
        rs.fit(Xm[:tr], y[:tr])
        m = rs.best_estimator_
        res = {"best_params": rs.best_params_, "cv_auc": rs.best_score_, "n_configs": min(p.n_iter, n_grid)}
        for split, sl in {"train": slice(0, tr), "test": slice(tr, te), "val": slice(te, n)}.items():
            prob = m.predict_proba(Xm[sl])[:, 1]
            pred = (prob >= p.threshold).astype(int)
            res[split] = _metrics(y[sl], pred, prob)
            if split == "val":
                res["val_pred"], res["val_prob"] = pred, prob
                res["cm"] = confusion_matrix(y[sl], pred, labels=[0, 1])
                if len(np.unique(y[sl])) > 1:
                    fpr, tpr, _ = roc_curve(y[sl], prob)
                    res["roc"] = (fpr, tpr)
        out["models"][name] = res
    out["base_rate_val"] = float(np.mean(y[te:]))
    out["majority_acc_val"] = float(max(np.mean(y[te:]), 1 - np.mean(y[te:])))
    return out


# ---------------------------------------------------------------------------
# 5. Backtesting (Sección 5.5, eq. 28) y métricas de riesgo (Sección 4.1.6)
# ---------------------------------------------------------------------------
def strategy_returns(signal: np.ndarray, val: pd.DataFrame, p: Params) -> np.ndarray:
    """signal_t (decidida al cierre de t) aplicada al retorno t->t+1.
    Se descuenta la comisión por cada cambio de posición (entrada o salida)."""
    r_next = val["Ret_next"].values / 100
    gross = r_next.copy()
    if p.stop_loss > 0 or p.take_profit > 0:
        # Peor/mejor movimiento intradía de la jornada t+1 respecto al cierre t
        lo = (val["Low_next"].values / val["Close"].values - 1)
        hi = (val["High_next"].values / val["Close"].values - 1)
        if p.stop_loss > 0:
            hit = lo <= -p.stop_loss
            gross = np.where(hit, -p.stop_loss, gross)
        if p.take_profit > 0:
            hit_tp = (hi >= p.take_profit) & ~((lo <= -p.stop_loss) if p.stop_loss > 0 else False)
            gross = np.where(hit_tp, p.take_profit, gross)
    pos = signal.astype(float)
    trades = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return pos * gross - trades * p.commission, int(trades.sum())


def risk_metrics(r: np.ndarray, p: Params, trades: int | None = None) -> dict:
    r = np.asarray(r, dtype=float)
    eq = np.cumprod(1 + r)
    cum = eq[-1] - 1
    years = len(r) / 252
    ann = (1 + cum) ** (1 / years) - 1 if years > 0 and cum > -1 else np.nan
    sd = r.std(ddof=1)
    rf_d = p.rf_annual / 252
    sharpe = (r.mean() - rf_d) / sd * np.sqrt(252) if sd > 1e-12 else np.nan
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
    mdd = (np.concatenate([[1.0], eq]) / peak - 1).min()
    calmar = ann / abs(mdd) if mdd < -1e-12 else np.nan
    var95 = r.mean() - 1.645 * sd
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    omega = gains / losses if losses > 1e-12 else np.nan
    p95, p5 = np.percentile(r, 95), np.percentile(r, 5)
    tail = abs(p95) / abs(p5) if abs(p5) > 1e-12 else np.nan
    return {"Retorno": cum, "Anualizado": ann, "Sharpe": sharpe, "Calmar": calmar,
            "MDD": mdd, "VaR95": var95, "Omega": omega, "Tail": tail,
            "Operaciones": trades, "Exposicion": np.nan}


def backtest(feat: pd.DataFrame, models: dict, p: Params):
    tr, te, n = models["split"]
    val = feat.iloc[te:n].copy().reset_index(drop=True)
    curves, table = {}, {}
    for name in MODEL_ORDER:
        sig = models["models"][name]["val_pred"]
        r, trades = strategy_returns(sig, val, p)
        curves[name] = np.cumprod(1 + r) - 1
        m = risk_metrics(r, p, trades)
        m["Exposicion"] = float(sig.mean())
        table[name] = m
    bh_sig = np.ones(len(val))
    r, trades = strategy_returns(bh_sig, val, p)
    curves["Benchmark Pasivo (Buy & Hold)"] = np.cumprod(1 + r) - 1
    m = risk_metrics(r, p, trades)
    m["Exposicion"] = 1.0
    table["Benchmark Pasivo (Buy & Hold)"] = m
    # Fecha efectiva de cada retorno = jornada t+1
    dates = val["Date_next"]
    return {"dates": dates, "curves": curves, "table": pd.DataFrame(table).T}


# ---------------------------------------------------------------------------
# 6. Monitoreo CRISP-ML (Sección 5.6, Tablas 7 y 9)
# ---------------------------------------------------------------------------
def drift_report(feat: pd.DataFrame, tr: int, te: int) -> dict:
    train, val = feat.iloc[:tr], feat.iloc[te:]
    ks_px = stats.ks_2samp(train["Close"], val["Close"])
    ks_r = stats.ks_2samp(train["Return"].dropna(), val["Return"].dropna())
    rb, rv = train["Return"].dropna(), val["Return"].dropna()
    mb, mv = rb.mean(), rv.mean()
    sb, sv = rb.std(), rv.std()
    kb, kv = stats.skew(rb), stats.skew(rv)
    cb, cv = stats.kurtosis(rb), stats.kurtosis(rv)
    rows = [
        ("Media Aritmética (μ)", "Δμ = |μ_base − μ_actual|", "0.50 · σ_base", mb, mv, abs(mb - mv), abs(mb - mv) > 0.5 * sb, True),
        ("Desviación Estándar (σ)", "Δσ = |σ_base − σ_actual|", "0.30 · σ_base", sb, sv, abs(sb - sv), abs(sb - sv) > 0.3 * sb, True),
        ("Coeficiente de Asimetría (S)", "ΔS = |S_base − S_actual|", "50 % de |S_base|", kb, kv, abs(kb - kv), abs(kb - kv) > 0.5 * abs(kb), False),
        ("Curtosis Excesiva (K)", "ΔK = |K_base − K_actual|", "50 % de |K_base|", cb, cv, abs(cb - cv), abs(cb - cv) > 0.5 * abs(cb), False),
    ]
    mom = pd.DataFrame(rows, columns=["Momento", "Fórmula", "Umbral", "Base", "Actual", "Delta", "Alerta", "pct"])
    return {"ks_price": (ks_px.statistic, ks_px.pvalue), "ks_ret": (ks_r.statistic, ks_r.pvalue),
            "moments": mom}


# ---------------------------------------------------------------------------
# 7. Orquestador
# ---------------------------------------------------------------------------
def run_asset(raw: pd.DataFrame, symbol: str, p: Params) -> dict:
    clean, log = clean_asset(raw, symbol, p)
    feat = compute_features(clean, p)
    # Columnas auxiliares de t+1 para backtesting
    nxt = clean.set_index("Date")[["High", "Low"]].shift(-1)
    nxt_dates = pd.Series(clean["Date"].shift(-1).values, index=clean["Date"])
    feat["High_next"] = feat["Date"].map(nxt["High"])
    feat["Low_next"] = feat["Date"].map(nxt["Low"])
    feat["Date_next"] = feat["Date"].map(nxt_dates)
    n = len(feat)
    tr, te = split_indices(n, p)
    log.update({"warmup_eliminadas": p.warmup, "registros_modelo": n,
                "train": tr, "test": te - tr, "val": n - te,
                "train_rango": (feat["Date"].iloc[0].date().isoformat(), feat["Date"].iloc[tr - 1].date().isoformat()),
                "test_rango": (feat["Date"].iloc[tr].date().isoformat(), feat["Date"].iloc[te - 1].date().isoformat()),
                "val_rango": (feat["Date"].iloc[te].date().isoformat(), feat["Date"].iloc[n - 1].date().isoformat())})
    train = feat.iloc[:tr]
    res = {"symbol": symbol, "name": THESIS_ASSETS.get(symbol, symbol), "log": log,
           "clean": clean, "feat": feat}
    res["desc"] = describe_returns(clean["Return"])
    res["desc_model"] = describe_returns(feat["Return"])
    res["counts"] = feat[FINAL_FEATURES].sum()
    res["counts_all"] = feat[CANDIDATE_FEATURES].sum()
    res["corr_all"] = train[CANDIDATE_FEATURES].corr()
    res["corr_final"] = train[FINAL_FEATURES].corr()
    res["vif_initial"] = vif(train[CANDIDATE_FEATURES])
    res["vif_final"] = vif(train[FINAL_FEATURES])
    res["cramer"] = cramers_v_table(train[FINAL_FEATURES], train["Target_Up"])
    res["pca"] = run_pca(train[FINAL_FEATURES], p.pca_threshold)
    res["models"] = train_models(feat, p)
    res["bt"] = backtest(feat, res["models"], p)
    res["drift"] = drift_report(feat, tr, te)
    res["class_balance"] = {"train": float(train["Target_Up"].mean()),
                            "test": float(feat["Target_Up"].iloc[tr:te].mean()),
                            "val": float(feat["Target_Up"].iloc[te:].mean())}
    return res


def pooled_collinearity(results: list[dict], p: Params) -> dict:
    """Matrices de correlación / VIF agregadas sobre los 5 activos (Figs. 12-13, Tabla 5)."""
    trains = []
    for r in results:
        tr, _, _ = r["models"]["split"]
        trains.append(r["feat"].iloc[:tr])
    T = pd.concat(trains, ignore_index=True)
    return {"n": len(T), "corr_all": T[CANDIDATE_FEATURES].corr(),
            "corr_final": T[FINAL_FEATURES].corr(),
            "vif_initial": vif(T[CANDIDATE_FEATURES]), "vif_final": vif(T[FINAL_FEATURES])}
