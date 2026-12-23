"""Transformações e métricas reproduzíveis do projeto de triagem de fraude."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SEED = 42

def limpar(df):
    """Verifica schema, exclui cópias exatas; não estima parâmetros."""
    required = {"Time", "Class", *FEATURES}
    if set(df.columns) != required:
        raise ValueError("Colunas diferentes do schema esperado.")
    df = df.copy()
    for c in df:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if df[["Time","Class"]].isna().any().any():
        raise ValueError("Time ou alvo ausente.")
    if not df.Class.isin([0, 1]).all():
        raise ValueError("Alvo deve ser binário.")
    if (df.Amount < 0).any() or (df.Time < 0).any():
        raise ValueError("Valor ou tempo negativo.")
    if np.isinf(df.to_numpy()).any():
        raise ValueError("Valor infinito.")
    return df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)

def dividir(df):
    """Blocos cronológicos de 24h, 12h e restante: sem empates entre blocos."""
    treino = df[df.Time < 86400].copy()
    validacao = df[(df.Time >= 86400) & (df.Time < 129600)].copy()
    teste = df[df.Time >= 129600].copy()
    assert treino.Time.max() < validacao.Time.min() <= validacao.Time.max() < teste.Time.min()
    assert len(treino)+len(validacao)+len(teste)==len(df)
    return treino, validacao, teste

def folds_temporais(treino):
    """Treino expansivo; validação sempre posterior, grupos de Time intactos."""
    t = treino.Time.to_numpy()
    folds = []
    for limite in (21600, 43200, 64800):
        a = np.flatnonzero(t < limite)
        b = np.flatnonzero((t >= limite) & (t < limite+21600))
        assert t[a].max() < t[b].min()
        assert treino.iloc[a].Class.nunique()==treino.iloc[b].Class.nunique()==2
        folds.append((a,b))
    return folds

def criar_pipeline(tipo):
    steps = [("imputacao", SimpleImputer(strategy="median"))]
    if tipo == "logistica":
        steps.append(("escala", StandardScaler()))
        model = LogisticRegression(max_iter=500, class_weight="balanced",
                                   random_state=SEED)
    elif tipo == "boosting":
        model = HistGradientBoostingClassifier(max_iter=100,
                                                early_stopping=False,
                                                random_state=SEED)
    else:
        raise ValueError(tipo)
    prep = ColumnTransformer([("num", Pipeline(steps), FEATURES)])
    return Pipeline([("prep", prep), ("modelo", model)])

def limiar_capacidade(prob, capacidade=.01):
    """Maior conjunto de alertas possível dentro da capacidade, incluindo empates."""
    prob = np.asarray(prob, dtype=float)
    if not 0 < capacidade < 1 or not len(prob) or not np.isfinite(prob).all():
        raise ValueError("Probabilidades/capacidade inválidas.")
    k = int(np.floor(len(prob)*capacidade))
    ranking = np.sort(prob)[::-1]
    if k == 0:
        return float(np.nextafter(ranking[0], np.inf))
    limite = ranking[k-1]
    if (prob >= limite).sum() > k:
        limite = np.nextafter(limite, np.inf)
    assert (prob >= limite).sum() <= k
    return float(limite)

def avaliar(y, prob, limiar):
    pred = (np.asarray(prob) >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(acuracia=accuracy_score(y,pred),
                precisao=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),
                f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,prob),
                ap=average_precision_score(y,prob),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
                alertas=int(fp+tp),taxa_alertas=(fp+tp)/len(y),
                fp_por_1000=1000*fp/len(y))

def wilson(acertos, n):
    if n==0:
        return (np.nan,np.nan)
    p=acertos/n; z=1.96
    centro=(p+z*z/(2*n))/(1+z*z/n)
    margem=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return centro-margem, centro+margem
