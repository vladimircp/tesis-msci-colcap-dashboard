"""
Análisis complementarios y pruebas de robustez (Sección 6.6 de la tesis).

Reproduce, con el mismo pipeline de la aplicación (pipeline.py), las tablas de la Sección 6.6:
  - IC 95% del ROC-AUC (bootstrap por bloques), prueba de permutación y corrección de Holm  -> auc
  - Umbral de decisión calibrado en el conjunto de prueba (índice de Youden)                 -> umbral
  - Composición de la variable objetivo (alza / baja / sin variación)                        -> composicion
  - Reentrenamiento excluyendo las jornadas sin variación                                     -> sin_ceros
  - PCA estandarizado (matriz de correlación) frente al PCA de covarianza                    -> pca
  - Backtesting con ejecución en la apertura t+1 y gravamen 4x1000                            -> backtest
  - Estrategias aleatorias con la misma exposición (permutación de la señal)                  -> aleatorias
  - Sensibilidad a la reconstrucción de la apertura y al volumen de control                   -> sensibilidad
  - Validación walk-forward de ventana expansiva                                              -> walk_forward
  - Redes LSTM, GRU y CNN reales en PyTorch (opcional, requiere torch)                         -> redes

Uso por línea de comandos:  python run_robustez.py [ruta/acciones_real.xlsx] [--sin-redes]
Las semillas son fijas, de modo que los resultados coinciden con los del documento.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

import pipeline as P

BUY_HOLD = "Benchmark Pasivo (Buy & Hold)"


def _log(msg, cb=None):
    print(msg, flush=True)
    if cb:
        cb(msg)


def _inputs(feat, p):
    X = feat[P.FINAL_FEATURES]
    return X, {"LSTM Proxy": P.lagged_matrix(X, p.lstm_window), "GRU Proxy": P.lagged_matrix(X, p.gru_window),
               "CNN Proxy": P.candle_image(feat, p.cnn_window)}


def _block_boot_auc(y, s, rng, B=2000, bl=10):
    n = len(y); nb = int(np.ceil(n / bl)); out = []
    for _ in range(B):
        st = rng.integers(0, n - bl + 1, nb)
        idx = np.concatenate([np.arange(a, a + bl) for a in st])[:n]
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        out.append(roc_auc_score(yy, s[idx]))
    return np.percentile(out, [2.5, 97.5])


def _perm_p(y, s, rng, B=2000):
    a = roc_auc_score(y, s); c = 0
    for _ in range(B):
        c += roc_auc_score(rng.permutation(y), s) >= a
    return (c + 1) / (B + 1)


def holm(pvals):
    pv = np.asarray(pvals, float); order = np.argsort(pv); m = len(pv); adj = np.empty(m); prev = 0
    for k, i in enumerate(order):
        prev = max(prev, min(1, (m - k) * pv[i])); adj[i] = prev
    return adj


def _stats(r):
    eq = np.cumprod(1 + r); pk = np.maximum.accumulate(np.concatenate([[1], eq]))
    mdd = (np.concatenate([[1], eq]) / pk - 1).min(); sd = r.std(ddof=1)
    return eq[-1] - 1, mdd, (r.mean() / sd * np.sqrt(252) if sd > 1e-12 else np.nan)


def _bt_open(sig, val, comm=0.0015, gmf=0.004):
    """Ejecución en la apertura t+1: el tramo nocturno usa la posición previa y el intradía la nueva."""
    c0 = val["Close"].values; o1 = val["Open_next"].values; c1 = val["Close_next"].values
    on = o1 / c0 - 1; idr = c1 / o1 - 1
    pos = sig.astype(float); prev = np.concatenate([[0.0], pos[:-1]])
    r = (1 + prev * on) * (1 + pos * idr) - 1
    r = r - np.abs(pos - prev) * comm - np.clip(prev - pos, 0, None) * gmf
    if pos[-1] == 1:
        r[-1] -= (comm + gmf)
    return r


# ------------------------------------------------------------------ bloques ---------------------------------------
def auc_y_umbral(base, p, cb=None):
    """IC del ROC-AUC, permutación + Holm, y umbral de Youden elegido en prueba y aplicado a validación."""
    rng = np.random.default_rng(42); spaces = P.search_spaces(p.seed); rows_a, rows_b = [], []
    for s, r in base.items():
        feat = r["feat"]; tr, te, n = r["models"]["split"]; y = feat["Target_Up"].values
        X, inputs = _inputs(feat, p)
        for name in P.MODEL_ORDER:
            m = r["models"]["models"][name]; yv = y[te:n]; pv = m["val_prob"]
            lo, hi = _block_boot_auc(yv, pv, rng); pp = _perm_p(yv, pv, rng)
            rows_a.append(dict(Emisor=r["name"], Modelo=name, AUC_test=m["test"]["ROC-AUC"], AUC_val=m["val"]["ROC-AUC"],
                               IC_lo=lo, IC_hi=hi, p_perm=pp, n_val=n - te))
            est = clone(spaces[name][0]).set_params(**m["best_params"])
            Xm = inputs.get(name, X.values.astype(float)); est.fit(Xm[:tr], y[:tr])
            pt = est.predict_proba(Xm[tr:te])[:, 1]; pv2 = est.predict_proba(Xm[te:n])[:, 1]
            fpr, tpr, th = roc_curve(y[tr:te], pt); thr = float(np.clip(th[np.argmax(tpr - fpr)], 0, 1))
            # se redondea para que los empates exactos con el umbral no dependan del ruido de punto flotante
            pred = (np.round(pv2, 10) >= np.round(thr, 10)).astype(int)
            val = feat.iloc[te:n].reset_index(drop=True)
            ret, trades = P.strategy_returns(pred, val, p); rm = P.risk_metrics(ret, p, trades)
            rows_b.append(dict(Emisor=r["name"], Modelo=name, Umbral=thr, Exactitud=accuracy_score(yv, pred),
                               BalAcc=balanced_accuracy_score(yv, pred), F1=f1_score(yv, pred, zero_division=0),
                               PredAlza=pred.mean() * 100, Retorno=rm["Retorno"], MDD=rm["MDD"], Sharpe=rm["Sharpe"]))
        _log(f"IC/umbral: {r['name']} listo", cb)
    A = pd.DataFrame(rows_a); A["p_holm"] = holm(A.p_perm.values)
    return A, pd.DataFrame(rows_b)


def objetivo(base, p, cb=None):
    """Composición alza/baja/sin variación y reentrenamiento sin jornadas de retorno cero."""
    comp, sin0 = [], []
    for s, r in base.items():
        feat = r["feat"]; tr, te, n = r["models"]["split"]
        for nm, sl in [("Entrenamiento", slice(0, tr)), ("Prueba", slice(tr, te)), ("Validación", slice(te, n))]:
            f = feat.iloc[sl]
            comp.append(dict(Emisor=r["name"], Conjunto=nm, Alza=(f.Ret_next > 0).mean() * 100,
                             Baja=(f.Ret_next < 0).mean() * 100, Sin_variacion=(f.Ret_next == 0).mean() * 100))
        f2 = feat[feat.Ret_next != 0].reset_index(drop=True); mm = P.train_models(f2, p)
        for name in P.MODEL_ORDER:
            mv = mm["models"][name]["val"]
            sin0.append(dict(Emisor=r["name"], Modelo=name, AUC_val=mv["ROC-AUC"], Exactitud=mv["Exactitud"],
                             PredAlza=mv["Pred_Alza_%"], Ingenuo=mm["majority_acc_val"], TasaAlza=mm["base_rate_val"], n=len(f2)))
        _log(f"Variable objetivo: {r['name']} listo", cb)
    return pd.DataFrame(comp), pd.DataFrame(sin0)


def pca_estandarizado(base):
    rows = []
    for s, r in base.items():
        tr = r["models"]["split"][0]; X = r["feat"][P.FINAL_FEATURES].iloc[:tr].astype(float)
        ev = PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_; ev0 = r["pca"]["explained"]; cum = np.cumsum(ev)
        rows.append(dict(Emisor=r["name"], PC1_cov=ev0[0] * 100, PC5_cov=np.cumsum(ev0)[4] * 100, PC1_std=ev[0] * 100,
                         PC5_std=cum[4] * 100, Componentes_80_std=int(np.searchsorted(cum, 0.8) + 1)))
    return pd.DataFrame(rows)


def backtesting(base, raw, p, cb=None, B=2000):
    """Escenarios de ejecución/4x1000 y comparación con estrategias aleatorias de igual exposición."""
    rng = np.random.default_rng(7); rows_e, rows_g = [], []
    for s, r in base.items():
        feat = r["feat"].copy(); tr, te, n = r["models"]["split"]
        cl, _ = P.clean_asset(raw, s, p); cmap = cl.set_index("Date")
        feat["Open_next"] = feat["Date_next"].map(cmap["Open"]); feat["Close_next"] = feat["Date_next"].map(cmap["Close"])
        val = feat.iloc[te:n].reset_index(drop=True)
        for name in P.MODEL_ORDER + ["Buy & Hold"]:
            sig = np.ones(len(val)) if name == "Buy & Hold" else r["models"]["models"][name]["val_pred"]
            b = _stats(P.strategy_returns(sig, val, p)[0])
            o = _stats(_bt_open(sig, val, gmf=0.0)); g = _stats(_bt_open(sig, val, gmf=0.004))
            rc = P.strategy_returns(sig, val, p)[0] - np.clip(np.concatenate([[0.0], sig[:-1].astype(float)]) - sig, 0, None) * 0.004
            if sig[-1] == 1:
                rc[-1] -= 0.004
            c = _stats(rc)
            rows_e.append(dict(Emisor=r["name"], Modelo=name, Ret_base=b[0], Ret_cierre_gmf=c[0], Ret_apertura=o[0],
                               Ret_apertura_gmf=g[0], MDD_base=b[1], MDD_ap_gmf=g[1], Expo=sig.mean(),
                               Trades=int(np.abs(np.diff(np.concatenate([[0], sig]))).sum())))
            if name != "Buy & Hold" and 0 < sig.mean() < 1:
                sh, md, ret = b[2], b[1], b[0]; csh = cmd = cr = 0
                for _ in range(B):
                    st = _stats(P.strategy_returns(rng.permutation(sig), val, p)[0])
                    csh += (st[2] >= sh) if not np.isnan(st[2]) else 0; cmd += st[1] >= md; cr += st[0] >= ret
                rows_g.append(dict(Emisor=r["name"], Modelo=name, Expo=sig.mean(), Ret=ret, MDD=md, Sharpe=sh,
                                   p_Sharpe=(csh + 1) / (B + 1), p_Ret=(cr + 1) / (B + 1), p_MDD=(cmd + 1) / (B + 1)))
        _log(f"Backtesting robusto: {r['name']} listo", cb)
    return pd.DataFrame(rows_e), pd.DataFrame(rows_g)


ESCENARIOS = {"Sin reconstrucción de apertura": dict(rebuild_open=False), "Volumen de control = 1": dict(control_volume=1),
              "Volumen de control = 1,000,000": dict(control_volume=1_000_000)}


def sensibilidad(base, raw, p, cb=None):
    rows = []
    for lab in ["Base"] + list(ESCENARIOS):
        pp = p if lab == "Base" else P.Params(**{**p.__dict__, **ESCENARIOS[lab]})
        for s in P.THESIS_ASSETS:
            if lab == "Base":
                f, mm = base[s]["feat"], base[s]["models"]
            else:
                cl, _ = P.clean_asset(raw, s, pp); f = P.compute_features(cl, pp); mm = P.train_models(f, pp)
            pre = f[f.Date < "2023-01-01"]
            npat = int(pre[["Pattern_Hammer", "Pattern_Engulfing", "Pattern_MorningStar"]].sum().sum())
            for name in P.MODEL_ORDER:
                rows.append(dict(Escenario=lab, Emisor=P.THESIS_ASSETS[s], Modelo=name,
                                 AUC_val=mm["models"][name]["val"]["ROC-AUC"], Patrones_pre2023=npat))
            _log(f"Sensibilidad: {lab} · {P.THESIS_ASSETS[s]} listo", cb)
    return pd.DataFrame(rows)


def walk_forward(base, p, bloque=110, cb=None):
    rows = []; spaces = P.search_spaces(p.seed)
    for s, r in base.items():
        feat = r["feat"]; tr, te, n = r["models"]["split"]; y = feat["Target_Up"].values
        X, inputs = _inputs(feat, p)
        cuts = list(range(tr, n, bloque))
        if n - cuts[-1] < 30:  # se une al bloque anterior un remanente demasiado pequeño
            cuts = cuts[:-1]
        cuts = cuts + [n]
        for name in P.MODEL_ORDER:
            Xm = inputs.get(name, X.values.astype(float)); probs = np.full(n, np.nan); fa = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                est = clone(spaces[name][0]).set_params(**r["models"]["models"][name]["best_params"])
                est.fit(Xm[:a], y[:a]); probs[a:b] = est.predict_proba(Xm[a:b])[:, 1]
                if len(np.unique(y[a:b])) > 1:
                    fa.append(roc_auc_score(y[a:b], probs[a:b]))
            rows.append(dict(Emisor=r["name"], Modelo=name, AUC_wf_total=roc_auc_score(y[tr:n], probs[tr:n]),
                             AUC_wf_val=roc_auc_score(y[te:n], probs[te:n]), AUC_fold_min=min(fa), AUC_fold_max=max(fa),
                             n_folds=len(fa), AUC_fijo_val=r["models"]["models"][name]["val"]["ROC-AUC"]))
        _log(f"Walk-forward: {r['name']} listo", cb)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- redes reales ---------------------------------------
def redes_reales(base, p, W=20, seeds=(42, 43, 44), cb=None):
    """LSTM y GRU (32 unidades, 20 sesiones × 12 señales) y CNN 1D (geometría OHLC de 20 velas) en PyTorch."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(max(1, torch.get_num_threads()))

    def seq_signals(feat):
        A = feat[P.FINAL_FEATURES].values.astype(np.float32)
        pad = np.vstack([np.zeros((W - 1, A.shape[1]), np.float32), A])
        return np.stack([pad[i:i + W] for i in range(len(A))])

    def seq_candles(feat):
        c = feat["Close"].values; ohlc = feat[["Open", "High", "Low", "Close"]].values; out = np.zeros((len(c), W, 4), np.float32)
        for i in range(len(c)):
            blk = ohlc[max(0, i - W + 1):i + 1] / c[i] * 100 - 100; out[i, W - len(blk):] = blk
        return out

    class RNN(nn.Module):
        def __init__(s, cell, d, h=32):
            super().__init__(); s.r = (nn.LSTM if cell == "LSTM" else nn.GRU)(d, h, batch_first=True)
            s.dp = nn.Dropout(0.2); s.o = nn.Linear(h, 1)

        def forward(s, x):
            y, _ = s.r(x); return s.o(s.dp(y[:, -1])).squeeze(-1)

    class CNN(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(d, 16, 3, padding=1), nn.ReLU(), nn.Conv1d(16, 16, 3, padding=1), nn.ReLU(),
                                nn.AdaptiveAvgPool1d(1))
            s.dp = nn.Dropout(0.2); s.o = nn.Linear(16, 1)

        def forward(s, x):
            return s.o(s.dp(s.c(x.transpose(1, 2)).squeeze(-1))).squeeze(-1)

    def fit_predict(kind, X, y, tr, seed):
        torch.manual_seed(seed); np.random.seed(seed); iv = int(tr * 0.85)
        mu = X[:iv].reshape(-1, X.shape[2]).mean(0); sd = X[:iv].reshape(-1, X.shape[2]).std(0) + 1e-6
        Xs = torch.tensor((X - mu) / sd); yt = torch.tensor(y, dtype=torch.float32)
        m = CNN(X.shape[2]) if kind == "CNN" else RNN(kind, X.shape[2])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lf = nn.BCEWithLogitsLoss()
        best = (-1, None, 0); bad = 0; g = torch.Generator().manual_seed(seed)
        for ep in range(60):
            m.train(); perm = torch.randperm(iv, generator=g)
            for k in range(0, iv, 64):
                b = perm[k:k + 64]; opt.zero_grad(); lf(m(Xs[b]), yt[b]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                a = roc_auc_score(y[iv:tr], torch.sigmoid(m(Xs[iv:tr])).numpy())
            if a > best[0]:
                best = (a, {k: v.clone() for k, v in m.state_dict().items()}, ep); bad = 0
            else:
                bad += 1
                if bad >= 8:
                    break
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad():
            return torch.sigmoid(m(Xs)).numpy(), best[2]

    rng = np.random.default_rng(42); rows = []
    for s, r in base.items():
        feat = r["feat"]; tr, te, n = r["models"]["split"]; y = feat["Target_Up"].values
        Xsig, Xc = seq_signals(feat), seq_candles(feat)
        for kind, X in [("LSTM", Xsig), ("GRU", Xsig), ("CNN", Xc)]:
            outs = [fit_predict(kind, X, y, tr, sd) for sd in seeds]
            pr = np.mean([o[0] for o in outs], 0); res = dict(Emisor=r["name"], Red=kind)
            for nm, sl in [("train", slice(0, tr)), ("test", slice(tr, te)), ("val", slice(te, n))]:
                pred = (pr[sl] >= 0.5).astype(int)
                res[f"AUC_{nm}"] = roc_auc_score(y[sl], pr[sl]); res[f"Acc_{nm}"] = accuracy_score(y[sl], pred)
            pred = (pr[te:n] >= 0.5).astype(int)
            res["F1_val"] = f1_score(y[te:n], pred, zero_division=0); res["PredAlza_val"] = pred.mean() * 100
            res["Epocas"] = np.mean([o[1] for o in outs]) + 1
            res["IC_lo"], res["IC_hi"] = _block_boot_auc(y[te:n], pr[te:n], rng)
            val = feat.iloc[te:n].reset_index(drop=True)
            rr, trades = P.strategy_returns(pred, val, p); rm = P.risk_metrics(rr, p, trades)
            res.update(Retorno=rm["Retorno"], MDD=rm["MDD"], Sharpe=rm["Sharpe"], Trades=trades)
            rows.append(res); _log(f"Redes reales: {r['name']} · {kind} listo", cb)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ orquestador -----------------------------------
def run_all(raw, base, p=None, redes=True, cb=None):
    """base: dict {símbolo: resultado de P.run_asset} para los 5 emisores de la tesis."""
    p = p or P.Params(); t0 = time.time(); out = {}
    out["auc"], out["umbral"] = auc_y_umbral(base, p, cb)
    out["composicion"], out["sin_ceros"] = objetivo(base, p, cb)
    out["pca"] = pca_estandarizado(base)
    out["backtest"], out["aleatorias"] = backtesting(base, raw, p, cb)
    out["sensibilidad"] = sensibilidad(base, raw, p, cb)
    out["walk_forward"] = walk_forward(base, p, cb=cb)
    if redes:
        try:
            out["redes"] = redes_reales(base, p, cb=cb)
        except ImportError:
            _log("PyTorch no está instalado: se omiten las redes reales (pip install -r requirements-dl.txt)", cb)
    _log(f"Análisis complementarios completos en {(time.time() - t0) / 60:.1f} min", cb)
    return out
