import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def executar_fase6_classificacao(df_integrado):
    """
    Fase 6: Classificação — Detector de Baixa Performance
    - Remoção estrita de variáveis com vazamento (Potência e PR).
    - One-Hot Encoding em PSKEY.
    - Split estratificado 80/20 (random_state=42).
    - SMOTE aplicado EXCLUSIVAMENTE no conjunto de treino.
    - Escalonamento seguro (StandardScaler) apenas para o KNN.
    - Otimização de hiperparâmetros (KNN vs Árvore).
    """
    print("=== FASE 6: CLASSIFICAÇÃO — DETECTOR DE BAIXA PERFORMANCE ===")
    
    df_clf = df_integrado[df_integrado['SLOPETRANSIENTIRRADIATION'] >= 200].dropna(subset=['baixa_performance']).copy()
    
    # Seleção de preditoras sem vazamento de dados
    X_raw = df_clf[[
        'SLOPETRANSIENTIRRADIATION', 'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED', 
        'hora_decimal', 'potencia_instalada_kwp', 'MPPT1VOLTAGE', 'INTERNALAIRTEMPERATURE', 
        'ARRAYINSULATIONRESISTANCE', 'GRIDFREQUENCY', 'PSKEY'
    ]]
    X_enc = pd.get_dummies(X_raw, columns=['PSKEY'], drop_first=True)
    y_clf = df_clf['baixa_performance'].astype(int)
    
    # Split Estratificado 80/20 com random_state=42
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_enc, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )
    
    # Balanceamento estrito com SMOTE apenas no Treino
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_c, y_train_c)
    
    # Preparação de escalonamento para o KNN
    cols_cont = ['SLOPETRANSIENTIRRADIATION', 'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED', 
                 'hora_decimal', 'potencia_instalada_kwp', 'MPPT1VOLTAGE', 'INTERNALAIRTEMPERATURE', 
                 'ARRAYINSULATIONRESISTANCE', 'GRIDFREQUENCY']
    
    scaler = StandardScaler()
    X_tr_knn = X_train_bal.copy()
    X_te_knn = X_test_c.copy()
    X_tr_knn[cols_cont] = scaler.fit_transform(X_train_bal[cols_cont])
    X_te_knn[cols_cont] = scaler.transform(X_test_c[cols_cont])
    
    res_clf = []
    
    # KNN Classifier
    for k in [3, 5, 7, 9]:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_tr_knn, y_train_bal)
        p_tr = knn.predict(X_tr_knn)
        p_te = knn.predict(X_te_knn)
        res_clf.append({
            'Modelo': f'KNN (K={k})',
            'Recall Treino': recall_score(y_train_bal, p_tr),
            'Recall Teste': recall_score(y_test_c, p_te),
            'F1 Treino': f1_score(y_train_bal, p_tr),
            'F1 Teste': f1_score(y_test_c, p_te)
        })
        
    # DecisionTree Classifier
    for depth in [2, 4, 8, 12, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(X_train_bal, y_train_bal)
        p_tr = tree.predict(X_train_bal)
        p_te = tree.predict(X_test_c)
        res_clf.append({
            'Modelo': f'Árvore (max_depth={depth})',
            'Recall Treino': recall_score(y_train_bal, p_tr),
            'Recall Teste': recall_score(y_test_c, p_te),
            'F1 Treino': f1_score(y_train_bal, p_tr),
            'F1 Teste': f1_score(y_test_c, p_te)
        })
        
    df_res_clf = pd.DataFrame(res_clf)
    print("--- COMPARAÇÃO DE MODELOS DE CLASSIFICAÇÃO ---")
    print(df_res_clf.round(3).to_string(index=False))
    
    return X_train_bal, y_train_bal, X_test_c, y_test_c, X_tr_knn, X_te_knn
