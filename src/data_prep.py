import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def executar_fase2_dataprep(inversores_raw, estacao_raw, usina_diario_raw):
    """
    Fase 2: Tratamento e Limpeza (Data Prep)
    - Remocao de colunas sem informação/constantes e justificativa para PRADIATIONH.
    - Conversao de datas e ordenacao cronologica.
    - Remocao de duplicadas (1 leitura por inversor/horario).
    - Tratamento de erros SCADA, leituras impossiveis e sensores travados.
    - Imputacao fundamentada de nulos.
    - Tratamento e diferenciacao de outliers.
    """
    print("=== FASE 2: TRATAMENTO E LIMPEZA (DATA PREP) ===")
    
    inversores_clean = inversores_raw.copy()
    estacao_clean = estacao_raw.copy()
    usina_diario_clean = usina_diario_raw.copy()
    
    # 2.1 Colunas sem Informação e Decisão sobre PRADIATIONH
    # Remoção de colunas 100% nulas ou constantes (variância zero)
    cols_vazias_inv = [c for c in inversores_clean.columns if inversores_clean[c].isnull().all() or inversores_clean[c].nunique() <= 1]
    cols_vazias_est = [c for c in estacao_clean.columns if estacao_clean[c].isnull().all() or estacao_clean[c].nunique() <= 1]
    
    inversores_clean = inversores_clean.drop(columns=cols_vazias_inv)
    estacao_clean = estacao_clean.drop(columns=cols_vazias_est)
    
    # Decisão textual sobre PRADIATIONH:
    # A coluna PRADIATIONH no resumo diário apresenta valores redundantes sem especificação clara.
    # Como não possui fundamento físico no cálculo direto do Performance Ratio e diverge de DAILYIRRADIATION,
    # a coluna é removida para evitar colinearidade e ruído na análise.
    usina_diario_clean = usina_diario_clean.drop(columns=['PRADIATIONH'], errors='ignore')
    
    # 2.2 Datas e Ordenação Cronológica
    inversores_clean['DEVICETIME'] = pd.to_datetime(inversores_clean['DEVICETIME'])
    estacao_clean['DEVICETIME'] = pd.to_datetime(estacao_clean['DEVICETIME'])
    usina_diario_clean['DATA'] = pd.to_datetime(usina_diario_clean['DATA'], format='%d/%m/%Y')
    
    inversores_clean = inversores_clean.sort_values(by=['PSKEY', 'DEVICETIME']).reset_index(drop=True)
    estacao_clean = estacao_clean.sort_values(by='DEVICETIME').reset_index(drop=True)
    usina_diario_clean = usina_diario_clean.sort_values(by='DATA').reset_index(drop=True)
    
    # 2.3 Remoção de Duplicadas
    dup_inv = inversores_clean.duplicated(subset=['PSKEY', 'DEVICETIME']).sum()
    dup_est = estacao_clean.duplicated(subset=['DEVICETIME']).sum()
    
    inversores_clean = inversores_clean.drop_duplicates(subset=['PSKEY', 'DEVICETIME']).reset_index(drop=True)
    estacao_clean = estacao_clean.drop_duplicates(subset=['DEVICETIME']).reset_index(drop=True)
    print(f"Duplicadas removidas -> Inversores: {dup_inv}, Estação: {dup_est}")
    
    # 2.4 Leituras Inválidas e Erros de Sensor
    # a) Código de erro de comunicação SCADA (2147483647 = Estouro de 32 bits)
    inversores_clean['TOTALACTIVEPOWER'] = inversores_clean['TOTALACTIVEPOWER'].replace(2147483647, np.nan)
    
    # b) Valores fisicamente impossíveis (irradiância e potência < 0)
    estacao_clean['SLOPETRANSIENTIRRADIATION'] = estacao_clean['SLOPETRANSIENTIRRADIATION'].apply(lambda x: 0.0 if x < 0 else x)
    inversores_clean['TOTALACTIVEPOWER'] = inversores_clean['TOTALACTIVEPOWER'].apply(lambda x: 0.0 if x < 0 else x)
    
    # c) Piranômetro à noite (forçar exatamente 0 W/m² fora do horário diurno 06:00 - 18:30)
    horas = estacao_clean['DEVICETIME'].dt.hour
    estacao_clean.loc[(horas < 6) | (horas >= 19), 'SLOPETRANSIENTIRRADIATION'] = 0.0
    
    # d) Sensores que travam (congelamento de sinal > 6 leituras iguais não-nulas consecutivas)
    def limpa_sensores_travados(df, col, max_rep=6):
        mesmo = df[col] == df[col].shift(1)
        grupo = (~mesmo).cumsum()
        contagem = df.groupby(grupo)[col].transform('count')
        df.loc[(contagem > max_rep) & (df[col] > 0), col] = np.nan
        return df

    inversores_clean = limpa_sensores_travados(inversores_clean, 'TOTALACTIVEPOWER')
    
    # 2.5 Imputação de Valores Nulos (Com Justificativa Técnica)
    """
    JUSTIFICATIVA DE IMPUTAÇÃO POR COLUNA:
    - Irradiância POA: PROIBIDO usar mediana. A mediana da irradiância diária é ZERO (devido à noite).
      Usar mediana imputaria zero no sol do meio-dia, destruindo o cálculo teóricos de geração.
      Aplica-se interpolação temporal de curtíssimo prazo (limit=2).
    - Temperatura Ambiente, Módulo e Vento: Interpolação temporal (variação física suave).
    - Potência Ativa (TOTALACTIVEPOWER): Reconstruída a partir da derivada do contador TODAYYIELD:
      P (W) = [TODAYYIELD(t) - TODAYYIELD(t-1)] / (5/60 h).
    """
    # Interpolação temporal na estação
    estacao_clean = estacao_clean.set_index('DEVICETIME')
    cols_met = ['SLOPETRANSIENTIRRADIATION', 'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED']
    estacao_clean[cols_met] = estacao_clean[cols_met].interpolate(method='time', limit=2)
    estacao_clean = estacao_clean.reset_index()
    
    # Reconstrução da potência nos inversores
    inversores_clean['DELTA_YIELD'] = inversores_clean.groupby('PSKEY')['TODAYYIELD'].diff()
    inversores_clean['POT_RECONSTRUIDA'] = inversores_clean['DELTA_YIELD'] / (5 / 60)
    inversores_clean['TOTALACTIVEPOWER'] = inversores_clean['TOTALACTIVEPOWER'].fillna(inversores_clean['POT_RECONSTRUIDA'])
    inversores_clean = inversores_clean.drop(columns=['DELTA_YIELD', 'POT_RECONSTRUIDA'])
    
    # 2.6 Outliers: Erro vs. Evento Físico Real
    """
    DIFERENCIAÇÃO DE OUTLIERS:
    - Pico de Borda de Nuvem (Cloud-Edge Effect): Surtos temporários de irradiância entre 1000 e 1300 W/m²
      causados por reflexão em nuvens cumulus. MANTIDOS INTACTOS (são reais).
    - Clipping de Potência: Curva achatada a 125 kW durante o pico do dia. MANTIDO INTACTO (limite AC do inversor).
    - Inversor Parado no Sol: Potência 0 kW com Irradiância > 400 W/m². MANTIDO INTACTO (é a falha a ser detectada).
    """
    return inversores_clean, estacao_clean, usina_diario_clean
