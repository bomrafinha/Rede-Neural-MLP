# Diretrizes de Integridade de Dados e Prevenção de Vazamento (Data Leakage)

Este documento dita os cuidados metodológicos estritos necessários para trabalhar com o dataset da NBA neste projeto.

## 1. O Problema das Transferências (`Tm == 'TOT'`)
- Na base da NBA (`dataset.csv`), quando um atleta é transferido durante a temporada, ele possui:
  - 1 linha com `Tm == 'TOT'` contendo a soma das estatísticas da temporada completa;
  - 1 linha individual para cada time em que jogou na mesma temporada.
- **Risco de Data Leakage**: Se mantivermos todas as linhas, o mesmo atleta aparecerá múltiplas vezes. Pior: uma linha dele pode cair no conjunto de treino e outra no conjunto de teste, gerando avaliação falsamente otimista e vazamento de dados.
- **Protocolo Obrigatório**:
  - Para jogadores transferidos, manter **apenas a linha consolidada (`TOT`)** e descartar as parciais por franquia;
  - Para jogadores que não foram transferidos, manter sua linha original de time.

## 2. Tratamento do Desbalanceamento Extremo
- O dataset tem aproximadamente 52 instâncias `Good` e 570 `Bad` (~8.3% positivos).
- **Divisão Estratificada**:
  - A divisão entre Treino e Teste (ex: 80% treino / 20% teste) deve ser **estratificada**, garantindo que a proporção de `Good` seja idêntica tanto em treino quanto em teste.
- **Métricas de Sucesso**:
  - Acurácia pura nunca deve ser utilizada como critério isolado. Um classificador trivial que chuta "Bad" para todos obterá ~91.6% de acurácia com 0% de utilidade.
  - O sucesso do modelo deve ser medido por **Recall de Good**, **Precisão de Good** e **F1-Score**.
  - O limiar de decisão (threshold) deve ser calibrado (não ficar restrito ao valor padrão 0.5).

## 3. Integridade do Pré-processamento
- **Cálculo de Parâmetros de Normalização**:
  - Mínimos e máximos (Min-Max) ou média e desvio padrão (Z-Score) devem ser calculados **apenas sobre o conjunto de treino** e aplicados posteriormente no conjunto de teste. Nunca calcular estatísticas globais sobre o dataset inteiro antes da divisão de treino/teste!
