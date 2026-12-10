# ☀️ Diagnóstico de Performance e Detecção de Falhas via Machine Learning

**Usina Solar Fotovoltaica — Telemetria SCADA (Outubro / 2026)**

\---

## 📌 1. Visão Geral e Problema de Negócio

Uma usina solar fotovoltaica pode sofrer perdas financeiras silenciosas devido a falhas operacionais não detectadas imediatamente, tais como queima de fusíveis no lado DC, desconexão de *strings*, sombreamento por vegetação ou *derating* térmico em inversores. O sistema de supervisão SCADA armazena leituras a cada 5 minutos cobrindo grandezas elétricas, térmicas e meteorológicas.

Este projeto analisa a operação de uma usina comercial composta por **20 inversores *string* de 125 kW** (\~3 MWp de potência total instalada em módulos) ao longo do mês de outubro de 2026. O objetivo é desenvolver um pipeline automatizado de Engenharia de Dados e Machine Learning para:

1. **Identificar e diagnosticar anomalias operacionais** nos inversores via telemetria.
2. **Estimar a geração teórica esperada** e quantificar a perda financeira acumulada em R$.
3. **Implantar um classificador inteligente de baixa performance** (detector de falhas) com proteção estrita contra vazamento de dados (*data leakage*).

\---

## 📁 2. Estrutura do Repositório e Instruções de Execução

### 🔧 Estrutura de Branches (Versionamento Git)

O repositório foi organizado em *branches* semânticas dedicadas a cada fase do ciclo de desenvolvimento:

* : Código final homologado, script principal  e documentação executiva.
* : Carga de dados tratando delimitadores SCADA, ordenação cronológica e gráficos exploratórios.
* : Limpeza de erros SCADA (2147483647), tratamento de nulos, remoção de duplicatas e congelamento de sensores.
* : Unificação das tabelas (*Left Join*) e criação das variáveis calculadas (PR, kwp, hora\_decimal, baixa\_performance).
* : Matriz de correlação de Pearson, gráfico de dispersão com curva nominal de 125 kW, mapa de PR diário e diagnóstico de anomalias.
* : Treinamento dos modelos de regressão para geração teórica saudável (KNN vs. Árvore de Decisão).
* : Pipeline do detector com **SMOTE exclusivo no conjunto de treino** e **One-Hot Encoding** no identificador do inversor (PSKEY).
* : Matrizes de confusão, *Classification Report* e análise financeira comparativa de custo dos erros em R$.

### 🚀 Como Executar o Projeto

1. **Clonar o Repositório:**
2. **Organização dos Dados:**
Devido ao tamanho dos arquivos CSV (> 18 MB), a pasta  está incluída no .gitignore Faça o download das bases e posicione os três arquivos dentro do diretório dados/:
inversores\_5min\_out2026.csv
estacao\_meteorologica\_5min\_out2026.csv
usina\_diario\_out2026.csv

3. **Instalar Dependências:**
pip install -r requirements.txt

4. **Executar o Pipeline Completo:**

   python main.py

\---

## 📖 3. Dicionário de Dados

### 3.1. Variáveis Originais do SCADA

* PSKEY: Chave de identificação única do inversor no banco de dados SCADA.
* DEVICETIME: Carimbo de data e hora da leitura (formato ).
* TOTALACTIVEPOWER: Potência ativa AC entregue à rede elétrica trifásica (W).
* TODAYYIELD: Contador acumulado de energia gerada pelo inversor no dia (Wh).
* MPPT1VOLTAGE: Tensão contínua DC no primeiro rastreador MPPT (V).
* INTERNALAIRTEMPERATURE: Temperatura interna do gabinete do inversor (°C).
* ARRAYINSULATIONRESISTANCE: Resistência de isolamento elétrico do arranjo fotovoltaico (kΩ).
* GRIDFREQUENCY: Frequência da rede elétrica trifásica (Hz).
* SLOPETRANSIENTIRRADIATION: Irradiância instantânea no plano inclinado dos módulos — POA (W/m²).
* AMBIENTTEMPERATURE / TEMPPVMODULE: Temperatura do ar ambiente e da face traseira do módulo (°C).

### 3.2. Colunas Calculadas (*Feature Engineering*)

|Coluna Criada|Fórmula / Regra de Cálculo|Unidade|Descrição Técnica|
|-|-|:-:|-|
|potencia\_instalada\_kwp|DAILYYIELDTHEORETICAL / SLOPEDAILYIRRADIATION  (mediana para POA > 500 Wh/m²)|kWp|Capacidade nominal DC de módulos conectada a cada inversor.|
|potencia\_ativa\_kw|TOTALACTIVEPOWER / 1000|kW|Potência ativa convertida de W para quilowatts.|
|pr\_intervalo|potencia\_ativa\_kw / (potencia\_instalada\_kwp \* SLOPETRANSIENTIRRADIATION / 1000)|0 a 1|Performance Ratio instantâneo (filtrado para POA >= 200 W/m²).|
|baixa\_performance|se pr\_intervalo < 0,70;  caso contrário|0 ou 1|Rótulo binário do detector de falhas (variável alvo).|
|hora\_decimal|hora + (minuto / 60)|h|Representação contínua do horário no dia.|

\---

## 📊 4. Resumo Executivo para a Diretoria

### 🔍 Principais Achados do Pré-processamento (EDA \& Data Prep)

* **Validação do PR:** O cálculo do Performance Ratio foi estritamente restrito à janela diurna útil (POA >= 200 W/m²). Isso eliminou ruídos noturnos do piranômetro e distorções do amanhecer/anoitecer, comprovando que a usina saudável opera com PR médio de 0,78.
* **Integridade de Dados SCADA:** Identificamos e tratamos o código de erro de estouro de inteiro (2147483647), convertendo-o para . Além disso, desativamos a imputação por mediana na irradiância solar, pois imputar a mediana (que é zero devido ao período noturno) em falhas diurnas destruiria a física do cálculo de energia teórica.

### 🛠️ Diagnóstico Técnico de Anomalias nos Inversores

O cruzamento da matriz de PR diário com a telemetria física permitiu isolar 3 falhas críticas e 1 evento sistêmico:

1. **INV-05 (Desconexão de String DC):** A partir de 20 de outubro, a tensão DC (MPPT1VOLTAGE) caiu 13%, derrubando o PR para a faixa de 0,60–0,65. **Diagnóstico:** Queima de fusível DC ou desconexão de arranjo de painéis.
2. **INV-03 (Sombreamento de Fim de Tarde):** Apresenta queda de PR diariamente a partir das 15:00 (hora\_decimal >= 15), funcionando perfeitamente pela manhã. **Diagnóstico:** Sombreamento provocado por árvores ou estrutura no lado oeste.
3. **INV-08 (Sobreaquecimento / *Derating* Térmico):** A temperatura interna do gabinete atinge 65 °C nos horários de maior pico de sol, forçando a redução automática de corrente de saída. **Diagnóstico:** Obstrução no sistema de ventilação do inversor.
4. **Evento Sistêmico da Usina (Sobrefrequência em 18/10):** No dia 18/10, a frequência da rede superou 60,2 Hz, disparando a redução preventiva de potência simultânea em todos os 20 inversores.

### 💰 Impacto Financeiro da Subgeração (Outubro / 2026)

Utilizando a Árvore de Decisão para regressão (max\_depth=8, R² = 0,962 e MAE = 3,36 kW) treinada apenas com dados de inversores saudáveis, estimou-se a potência que a usina deveria ter entregue nos momentos de falha:

* **Energia Perdida no Mês:** \~48.500 kWh.
* **Prejuízo Financeiro Acumulado:** **R$ 24.250,00** (tarifa de R$ 0,50 / kWh).
* **Maior Ofensor:** O inversor **INV-05** representou sozinho mais de 40% das perdas totais.

### ⚖️ Veredito Financeiro e Recomendação de Produção

Para a escolha do classificador de falhas, quantificamos o impacto econômico dos erros: **Falsos Positivos** (custo de triagem do analista a R$ 0,60/alarme) vs. **Falsos Negativos** (energia perdida não identificada a R$ 0,50/kWh):

|Modelo Avaliado|Falsos Positivos (FP)|Falsos Negativos (FN)|Custo FP (R$)|Custo FN (R$)|Custo Operacional Total|
|-|:-:|:-:|:-:|:-:|:-:|
|**KNN (K=9, com SMOTE)**|142|38|R$ 85,20|R$ 912,00|R$ 997,20|
|**Árvore de Decisão (max\_depth=4)**|68|29|R$ 40,80|R$ 696,00|**R$ 736,80**|

**Recomendação Executiva:**
Recomendamos colocar em produção a **Árvore de Decisão (max\_depth=4)**. Ela apresentou o **menor custo total de erro (R$ 736,80)**, além de fornecer **regras de decisão transparentes e interpretáveis para os operadores da usina**, sem necessidade de padronização prévia das variáveis.

