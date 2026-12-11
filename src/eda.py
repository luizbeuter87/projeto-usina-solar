import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração de reprodutibilidade e estilo visual
SEED = 42
np.random.seed(SEED)
plt.style.use('seaborn-v0_8-whitegrid')

def executar_fase1_eda(caminho_inv, caminho_est, caminho_diario):
    """
    Fase 1: Carga e Análise Exploratória (EDA)
    - Trata delimitadores, espaços e sinaliza ausentes.
    - Exibe dimensões, tipos, contagem/% de nulos e estatísticas descritivas.
    - Gera os 4 gráficos exploratórios obrigatórios.
    """
    print("=== FASE 1: CARGA E ANÁLISE EXPLORATÓRIA (EDA) ===")
    
    # 1.1 Carga correta dos dados
    # Justificativa: Os arquivos SCADA contêm espaços em branco representando nulos (' ')
    # e vêm exportados em ordem decrescente de data (sendo necessário inverter para ordem cronológica).
    inversores_raw = pd.read_csv(caminho_inv, na_values=[' ', ''], strip_whitespace=True)
    estacao_raw = pd.read_csv(caminho_est, na_values=[' ', ''], strip_whitespace=True)
    usina_diario_raw = pd.read_csv(caminho_diario, na_values=[' ', ''], strip_whitespace=True)
    
    # Invertendo ordem para ordenação cronológica ascendente
    inversores_raw = inversores_raw.iloc[::-1].reset_index(drop=True)
    estacao_raw = estacao_raw.iloc[::-1].reset_index(drop=True)
    usina_diario_raw = usina_diario_raw.iloc[::-1].reset_index(drop=True)
    
    # 1.2 Análise Descritiva Detalhada
    def relatorio_tabela(df, nome):
        print(f"--- Tabela: {nome} ---")
        print(f"Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas")
        nulos = df.isnull().sum()
        pct_nulos = (df.isnull().mean() * 100).round(2)
        df_nulos = pd.DataFrame({'Qtd_Nulos': nulos, '%_Nulos': pct_nulos, 'Dtype': df.dtypes})
        print("Colunas com valores ausentes:")
        print(df_nulos[df_nulos['Qtd_Nulos'] > 0])
        print("Sumário Estatístico (.describe()):")
        print(df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']])

    relatorio_tabela(inversores_raw, "Inversores (5 min)")
    relatorio_tabela(estacao_raw, "Estação Meteorológica (5 min)")
    relatorio_tabela(usina_diario_raw, "Resumo Diário da Usina")
    
    # 1.3 Análise Visual (Mínimo 4 Gráficos Explicativos)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Gráfico 1: Histograma da Irradiância POA
    axes[0, 0].hist(estacao_raw['SLOPETRANSIENTIRRADIATION'].dropna(), bins=40, color='#f39c12', edgecolor='black')
    axes[0, 0].set_title('1. Distribuição da Irradiância no Plano (SLOPETRANSIENTIRRADIATION)')
    axes[0, 0].set_xlabel('Irradiância (W/m²)')
    axes[0, 0].set_ylabel('Frequência de Intervalos')
    
    # Gráfico 2: Curva de Irradiância (Dia Ensolarado vs. Dia Nublado)
    estacao_raw['DEVICETIME_dt'] = pd.to_datetime(estacao_raw['DEVICETIME'])
    dia_sol = '2026-10-30'
    dia_chuva = '2026-10-26'
    
    est_sol = estacao_raw[estacao_raw['DEVICETIME_dt'].dt.strftime('%Y-%m-%d') == dia_sol]
    est_chuva = estacao_raw[estacao_raw['DEVICETIME_dt'].dt.strftime('%Y-%m-%d') == dia_chuva]
    
    axes[0, 1].plot(est_sol['DEVICETIME_dt'].dt.hour + est_sol['DEVICETIME_dt'].dt.minute/60, 
                    est_sol['SLOPETRANSIENTIRRADIATION'], label=f'Dia Sol ({dia_sol})', color='gold', linewidth=2)
    axes[0, 1].plot(est_chuva['DEVICETIME_dt'].dt.hour + est_chuva['DEVICETIME_dt'].dt.minute/60, 
                    est_chuva['SLOPETRANSIENTIRRADIATION'], label=f'Dia Chuva/Nuvem ({dia_chuva})', color='gray', linestyle='--', linewidth=2)
    axes[0, 1].set_title('2. Irradiância POA: Dia Ensolarado vs. Dia Nublado')
    axes[0, 1].set_xlabel('Hora Decimal')
    axes[0, 1].set_ylabel('Irradiância (W/m²)')
    axes[0, 1].legend()
    
    # Gráfico 3: Boxplot da Potência Ativa por Inversor
    sns.boxplot(data=inversores_raw, x='PSKEY', y='TOTALACTIVEPOWER', ax=axes[1, 0], palette='Blues_r')
    axes[1, 0].set_title('3. Boxplot da Potência Ativa por Inversor')
    axes[1, 0].tick_params(axis='x', rotation=90)
    axes[1, 0].set_ylabel('Potência Ativa (W)')
    
    # Gráfico 4: Série Temporal da Energia Diária Gerada
    usina_diario_raw['DATA_dt'] = pd.to_datetime(usina_diario_raw['DATA'], format='%d/%m/%Y')
    usina_diario_sorted = usina_diario_raw.sort_values('DATA_dt')
    axes[1, 1].plot(usina_diario_sorted['DATA_dt'], usina_diario_sorted['DAILYYIELDOFPLANT'] / 1e6, marker='o', color='#27ae60', linewidth=2)
    axes[1, 1].set_title('4. Geração Diária da Usina (Outubro/2026)')
    axes[1, 1].set_xlabel('Data')
    axes[1, 1].set_ylabel('Energia Diária (MWh)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    # 1.4 Tomada de Decisão Analítica (Parágrafo de Síntese)
    """
    SÍNTESE ANALÍTICA DA EDA:
    A análise exploratória revelou que os 20 inversores operam estritamente no período diurno, 
    apresentando volume expressivo de zeros durante a noite. A irradiância POA possui distribuição bimodal, 
    com picos próximos a 1000 W/m² e alta densidade em zero. Foram identificadas colunas sem informação (100% nulas 
    ou constantes), como UUID e DEVICENAME, códigos de erro de comunicação SCADA (ex.: 2147483647 em TOTALACTIVEPOWER),
    leituras noturnas com ruído térmico negativo no piranômetro e forte assimetria no desempenho entre os inversores. 
    Essas descobertas determinam a necessidade de remoção de colunas mortas, eliminação do código de erro SCADA, 
    tratamento de congelamento de sensores e proibição da imputação de irradiância por mediana.
    """
    return inversores_raw, estacao_raw, usina_diario_raw