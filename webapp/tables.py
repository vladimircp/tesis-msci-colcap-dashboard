"""Tablas de la tesis construidas a partir de los resultados del pipeline.
Cada función devuelve un DataFrame ya formateado tal como aparece en el documento."""
import numpy as np
import pandas as pd

from pipeline import CANDIDATE_FEATURES, EXCLUDED_FEATURES, FINAL_FEATURES, MODEL_ORDER


def pct(v, d=2):
    return "N/A" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v*100:.{d}f}%"


def num(v, d=3):
    return "N/A" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def t_coverage(results):
    rows = []
    for r in results:
        L = r["log"]
        rows.append({"Nemotécnico": r["symbol"], "Fecha de Inicio": L["fecha_inicio"], "Fecha de Finalización": L["fecha_fin"],
                     "Registros Brutos": L["registros_brutos"], "Jornadas sin Negociación": L["jornadas_sin_negociacion"],
                     "Registros Modelables": L["registros_modelo"]})
    return pd.DataFrame(rows)


def t_cleaning(results):
    rows = []
    for r in results:
        L = r["log"]
        rows.append({"Emisor": r["name"], "Nulos imputados": L["nulos_imputados"],
                     "Anomalías (precio ≤ 0 / vol < 0)": L["anomalias_corregidas"],
                     "Jornadas sin negociación (vol. control)": L["jornadas_sin_negociacion"],
                     "Velas OHLC incoherentes": L["velas_incoherentes"],
                     "Aperturas reconstruidas": L["aperturas_reconstruidas"],
                     "Filas de calentamiento": L["warmup_eliminadas"]})
    return pd.DataFrame(rows)


def t_splits(results):
    rows = []
    for r in results:
        L = r["log"]
        rows.append({"Emisor": r["name"],
                     "Entrenamiento": f"{L['train']} ({L['train_rango'][0]} a {L['train_rango'][1]})",
                     "Prueba": f"{L['test']} ({L['test_rango'][0]} a {L['test_rango'][1]})",
                     "Validación": f"{L['val']} ({L['val_rango'][0]} a {L['val_rango'][1]})"})
    return pd.DataFrame(rows)


def t_desc(r):
    d = r["desc"]
    return pd.DataFrame({"Métrica / Parámetro": ["Número de Observaciones", "Media Aritmética (μ)", "Volatilidad Diaria (σ)",
                                                 "Coeficiente de Asimetría", "Curtosis de Fisher", "Estadístico Jarque-Bera",
                                                 "Valor P (Jarque-Bera)"],
                         "Valor Cuantitativo": [f"{d['n']:,}", f"{d['mean']:.4f}%", f"{d['std']:.4f}%", f"{d['skew']:.4f}",
                                                f"{d['kurt']:.4f}", f"{d['jb']:,.2f}", f"{d['jb_p']:.4e}"]})


def t_counts(r):
    n = len(r["feat"])
    c = r["counts"]
    return pd.DataFrame({"Variable Lógica": FINAL_FEATURES, "Ocurrencias (1)": [int(c[f]) for f in FINAL_FEATURES],
                         "Proporción (%)": [f"{c[f]/n*100:.2f}%" for f in FINAL_FEATURES]})


def t_vif(r):
    vi, vf = r["vif_initial"], r["vif_final"]
    return pd.DataFrame({"Variable Predictora": CANDIDATE_FEATURES,
                         "Filtro": ["EXCLUIDA" if f in EXCLUDED_FEATURES else "INCLUIDA" for f in CANDIDATE_FEATURES],
                         "VIF Inicial": [num(vi.get(f, np.nan)) for f in CANDIDATE_FEATURES],
                         "VIF Residual (Final)": ["N/A" if f in EXCLUDED_FEATURES else num(vf.get(f, np.nan)) for f in CANDIDATE_FEATURES]})


def t_loadings(r, k=5):
    L = r["pca"]["loadings"].iloc[:, :k]
    out = L.reset_index().rename(columns={"index": "Variable Lógica"})
    for c in out.columns[1:]:
        out[c] = out[c].map(lambda v: f"{v:.4f}")
    return out


def t_metrics(r, split="val"):
    rows = []
    for m in MODEL_ORDER:
        x = r["models"]["models"][m][split]
        rows.append({"Modelo": m, "Exactitud": pct(x["Exactitud"]), "Precisión": pct(x["Precisión"]),
                     "Sensibilidad": pct(x["Sensibilidad"]), "F1-Score": pct(x["F1"]), "ROC-AUC": num(x["ROC-AUC"]),
                     "MAE": num(x["MAE"]), "RMSE": num(x["RMSE"])})
    return pd.DataFrame(rows)


def t_risk(r):
    T = r["bt"]["table"]
    rows = []
    for k, x in T.iterrows():
        rows.append({"Modelo / Estrategia": k, "Retorno Acumulado Neto": pct(x["Retorno"]), "Ratio de Sharpe": num(x["Sharpe"], 2),
                     "Ratio de Calmar": num(x["Calmar"], 2), "Drawdown Máximo": pct(x["MDD"]), "VaR 95% Diario": pct(x["VaR95"]),
                     "Ratio Omega": num(x["Omega"], 2), "Tail Ratio": num(x["Tail"], 2),
                     "Operaciones": int(x["Operaciones"]), "Exposición": pct(x["Exposicion"], 1)})
    return pd.DataFrame(rows)


def t_cm(r, m):
    tn, fp, fn, tp = r["models"]["models"][m]["cm"].ravel()
    return pd.DataFrame({"Estado Real": ["Real = 0 (No Alza)", "Real = 1 (Alza)"],
                         "Predicción = 0 (No Alza)": [f"Verdadero Negativo (TN): {tn}", f"Falso Negativo (FN): {fn}"],
                         "Predicción = 1 (Alza)": [f"Falso Positivo (FP): {fp}", f"Verdadero Positivo (TP): {tp}"]})


def t_moments(r):
    M = r["drift"]["moments"]
    out = []
    for _, x in M.iterrows():
        f = (lambda v: f"{v:.4f}%") if x["pct"] else (lambda v: f"{v:.4f}")
        out.append({"Momento Estadístico": x["Momento"], "Fórmula de Comparación": x["Fórmula"], "Umbral Crítico": x["Umbral"],
                    "Valor Base (Train)": f(x["Base"]), "Valor Actual (Validación)": f(x["Actual"]),
                    "Desviación Observada (Δ)": f(x["Delta"]), "Alerta de Drift": "DERIVA" if x["Alerta"] else "OK"})
    return pd.DataFrame(out)


def t_ks(results):
    rows = []
    for r in results:
        sp, pp = r["drift"]["ks_price"]
        sr, pr = r["drift"]["ks_ret"]
        rows.append({"Compañía / Activo": r["name"], "KS Precio": f"{sp:.4f}", "p-value Precio": f"{pp:.4e}",
                     "KS Retornos": f"{sr:.4f}", "p-value Retornos": f"{pr:.4e}",
                     "Deriva Detectada": ("Precio: SÍ" if pp < 0.05 else "Precio: NO") + " / " + ("Retornos: SÍ" if pr < 0.05 else "Retornos: NO")})
    return pd.DataFrame(rows)


def t_hyper(results):
    rows = []
    for m in MODEL_ORDER:
        row = {"Modelo": m}
        for r in results:
            bp = r["models"]["models"][m]["best_params"]
            row[r["name"]] = ", ".join(f"{k}={v}" for k, v in bp.items())
        rows.append(row)
    return pd.DataFrame(rows)


def all_tables(r):
    d = {"Descriptivas": t_desc(r), "Frecuencias": t_counts(r), "VIF": t_vif(r), "PCA_Loadings": t_loadings(r),
         "Metricas_Validacion": t_metrics(r, "val"), "Metricas_Prueba": t_metrics(r, "test"),
         "Metricas_Entrenamiento": t_metrics(r, "train"), "Riesgo_Backtesting": t_risk(r), "Monitoreo": t_moments(r)}
    for m in MODEL_ORDER:
        d[f"CM_{m.replace(' ', '_')}"] = t_cm(r, m)
    return d
