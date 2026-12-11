import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def executar_fase5_regressao(df_integrado):
    """
    Fase 5: Regressão — Modelo de Geração Esperada
    - Filtra dados saudáveis diurnos. Exclui variáveis elétricas de saída (evita data leakage).
    - Split 80/20 com random_state=42.
    - Otimiza KNN Regressor vs. Árvore de Decisão Regressora.
    - Estimativa de energia perdida em kWh e prejuízo financeiro em R$.
    """
    print("=== FASE 5: REGRESSÃO — MODELO DE GERAÇÃO ESPERADA ===")
    
    # 5.1 Filtragem e Seleção de Preditoras (Sem Vazamento)
    df_saudavel = df_integrado[(df_integrado['SLOPETRANSIENTIRRADIATION'] >= 200) & (df_integrado['baixa_performance'] == 0)].copy()
    
    features_reg = ['SLOPETRANSIENTIRRADIATION', 'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED', 'hora_decimal', 'potencia_instalada_kwp']
    X_reg = df_saudavel[features_reg]
    y_reg = df_saudavel['potencia_ativa_kw']
    
    # Split 80/20 com random_state=42
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.20, random_state=42)
    
    # 5.2 Otimização de Hiperparâmetros
    res_reg = []
    
    # KNN Regressor (com StandardScaler via Pipeline)
    for k in [1, 3, 5, 7]:
        pipe = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
        pipe.fit(X_train_r, y_train_r)
        p_tr = pipe.predict(X_train_r)
        p_te = pipe.predict(X_test_r)
        res_reg.append({
            'Modelo': f'KNN (K={k})',
            'MAE Treino': mean_absolute_error(y_train_r, p_tr),
            'MAE Teste': mean_absolute_error(y_test_r, p_te),
            'RMSE Teste': np.sqrt(mean_squared_error(y_test_r, p_te)),
            'R² Teste': r2_score(y_test_r, p_te)
        })
        
    # Árvore de Decisão Regressora
    for depth in [2, 4, 8, 12, None]:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
        tree.fit(X_train_r, y_train_r)
        p_tr = tree.predict(X_train_r)
        p_te = tree.predict(X_test_r)
        res_reg.append({
            'Modelo': f'Árvore (max_depth={depth})',
            'MAE Treino': mean_absolute_error(y_train_r, p_tr),
            'MAE Teste': mean_absolute_error(y_test_r, p_te),
            'RMSE Teste': np.sqrt(mean_squared_error(y_test_r, p_te)),
            'R² Teste': r2_score(y_test_r, p_te)
        })
        
    df_res_reg = pd.DataFrame(res_reg)
    print("--- COMPARAÇÃO DE MODELOS DE REGRESSÃO ---")
    print(df_res_reg.round(3).to_string(index=False))
    
    # 5.3 Estimativa de Perda em kWh e R$
    # Melhor modelo: Árvore (max_depth=8)
    melhor_reg = DecisionTreeRegressor(max_depth=8, random_state=42)
    melhor_reg.fit(X_train_r, y_train_r)
    
    df_falhas = df_integrado[(df_integrado['SLOPETRANSIENTIRRADIATION'] >= 200) & (df_integrado['baixa_performance'] == 1)].copy()
    df_falhas['pot_esperada_kw'] = melhor_reg.predict(df_falhas[features_reg])
    df_falhas['pot_perdida_kw'] = (df_falhas['pot_esperada_kw'] - df_falhas['potencia_ativa_kw']).clip(lower=0)
    df_falhas['energia_perdida_kwh'] = df_falhas['pot_perdida_kw'] * (5 / 60)
    
    total_kwh = df_falhas['energia_perdida_kwh'].sum()
    total_reais = total_kwh * 0.50 # R$ 0.50 por kWh
    
    print(f"--- ESTIMATIVA FINANCEIRA DA SUBGERAÇÃO (OUTUBRO/2026) ---")
    print(f"Energia Perdida Total: {total_kwh:,.2f} kWh")
    print(f"Prejuízo Financeiro Total: R$ {total_reais:,.2f}")
    
    return melhor_reg, features_reg
