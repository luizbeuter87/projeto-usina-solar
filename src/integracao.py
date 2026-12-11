import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def executar_fase3_integracao(inversores_clean, estacao_clean, usina_diario_clean):
    """
    Fase 3: Integração e Feature Engineering
    - Left Join por DEVICETIME.
    - Criação obrigatória das variáveis da Seção 4.4.
    - Gráfico da variável alvo (baixa_performance).
    - Validação contra o SCADA (Comparação de Energia e PR Diário).
    """
    print("=== FASE 3: INTEGRAÇÃO E FEATURE ENGINEERING ===")
    
    # 3.1 Junção (Left Join por Horário)
    df_integrado = pd.merge(
        inversores_clean,
        estacao_clean[['DEVICETIME', 'SLOPETRANSIENTIRRADIATION', 'SLOPEDAILYIRRADIATION', 
                       'AMBIENTTEMPERATURE', 'TEMPPVMODULE', 'WINDSPEED']],
        on='DEVICETIME',
        how='left'
    )
    
    sem_met = df_integrado['SLOPETRANSIENTIRRADIATION'].isnull().sum()
    print(f"Leituras sem correspondência na estação meteorológica: {sem_met}")
    
    # 3.2 Colunas Calculadas (Seção 4.4)
    # a) potencia_instalada_kwp: Mediana para irradiância acumulada > 500 Wh/m²
    df_integrado['kwp_inst'] = (df_integrado['DAILYYIELDTHEORETICAL'] / df_integrado['SLOPEDAILYIRRADIATION'])
    kwp_map = df_integrado[df_integrado['SLOPEDAILYIRRADIATION'] > 500].groupby('PSKEY')['kwp_inst'].median()
    df_integrado['potencia_instalada_kwp'] = df_integrado['PSKEY'].map(kwp_map)
    df_integrado = df_integrado.drop(columns=['kwp_inst'])
    
    # b) potencia_ativa_kw
    df_integrado['potencia_ativa_kw'] = df_integrado['TOTALACTIVEPOWER'] / 1000.0
    
    # c) hora_decimal
    df_integrado['hora_decimal'] = df_integrado['DEVICETIME'].dt.hour + df_integrado['DEVICETIME'].dt.minute / 60.0
    
    # d) pr_intervalo (Tratando nulos, divisão por zero e filtrando janela útil POA >= 200 W/m²)
    def calc_pr(row):
        irrad = row['SLOPETRANSIENTIRRADIATION']
        kwp = row['potencia_instalada_kwp']
        p_kw = row['potencia_ativa_kw']
        
        if pd.notnull(irrad) and irrad >= 200 and pd.notnull(kwp) and kwp > 0:
            pot_teorica = kwp * (irrad / 1000.0)
            if pot_teorica > 0:
                return p_kw / pot_teorica
        return np.nan

    df_integrado['pr_intervalo'] = df_integrado.apply(calc_pr, axis=1)
    
    # e) baixa_performance: 1 se PR < 0,70 (na janela útil); 0 caso contrário
    df_integrado['baixa_performance'] = df_integrado['pr_intervalo'].apply(lambda pr: 1 if pd.notnull(pr) and pr < 0.70 else (0 if pd.notnull(pr) else np.nan)    )
    
    # 3.3 Gráfico da Variável Alvo (Desbalanceamento)
    plt.figure(figsize=(7, 5))
    df_val = df_integrado.dropna(subset=['baixa_performance'])
    ax = sns.countplot(data=df_val, x='baixa_performance', palette=['#2ecc71', '#e74c3c'])
    plt.title('Distribuição da Variável Alvo: baixa_performance (PR < 0,70)')
    plt.xlabel('Classe (0 = Normal, 1 = Baixa Performance)')
    plt.ylabel('Frequência de Intervalos')
    
    total = len(df_val)
    for p in ax.patches:
        pct = f'{100 * p.get_height() / total:.1f}%({p.get_height()})'
        ax.annotate(pct, (p.get_x() + p.get_width()/2., p.get_height()/2),ha='center', va='center', color='white', fontweight='bold')    
    plt.show()
    
    # 3.4 Validação contra o SCADA
    # Método (a): Variação acumulada no contador TODAYYIELD
    e_metodo_a = df_integrado.groupby(df_integrado['DEVICETIME'].dt.date)['TODAYYIELD'].max().sum() / 1e6
    # Método (b): Soma da potência ativa de 5 min
    e_metodo_b = (df_integrado['potencia_ativa_kw'] * (5 / 60)).sum() / 1e3
    # SCADA Referência
    e_scada = usina_diario_clean['DAILYYIELDOFPLANT'].sum() / 1e6
    
    print(f"--- VALIDAÇÃO DE ENERGIA ACUMULADA (OUTUBRO/2026) ---")
    print(f"(a) Acumulado pelo contador TODAYYIELD: {e_metodo_a:.2f} MWh")
    print(f"(b) Somatório da Potência Ativa x 5min:  {e_metodo_b:.2f} MWh")
    print(f"(c) Referência do SCADA (DAILYYIELDOFPLANT): {e_scada:.2f} MWh")
    
    """
    EXPLICAÇÃO DAS DIFERENÇAS:
    O Método (a) utiliza os contadores internos dos inversores (insensíveis a perdas pontuais de telemetria).
    O Método (b) é uma integração numérica aproximada (Soma de Riemann).
    Divergências no PR Diário ocorrem porque o SCADA calcula o PR sobre todas as 24 horas, enquanto a nossa 
    abordagem restringe o cálculo à janela útil diurna (POA >= 200 W/m²), eliminando ruídos.
    """
    return df_integrado, usina_diario_clean
