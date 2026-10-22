---
name: nba-data-pipeline
description: >-
  Use this skill when processing, cleaning, encoding, normalizing, and splitting
  the NBA basketball dataset in pure Ruby without external ML libraries.
---

# NBA Data Pipeline Skill (Ruby Puro)

Este skill fornece procedimentos padronizados para ingestão, limpeza, engenharia de atributos e divisão de dados para o dataset da NBA (`dataset.csv`).

## Procedimentos e Etapas

### 1. Ingestão e Sanitização do CSV
O dataset possui detalhes que exigem tratamento rigoroso:
- **Coluna Duplicada com Formato Brasileiro**: A coluna `FG%.1` contém números decimais separados por vírgula (ex: `"0,482"`). Esta coluna deve ser descartada, priorizando `FG%` (com ponto).
- **Linhas Corrompidas / Nulas**:
  - A linha 218 é completamente nula e deve ser descartada.
  - A linha 462 (Kristaps Porziņģis) possui valores estatísticos mas o target `Performance` é nulo; deve ser descartada do conjunto de treino/teste de classificação ou imputada com embasamento justificado.
- **Divisões por Zero em Porcentagens**:
  - `FT%` possui nulos quando `FTA == 0`. Imputar com `0.0`.
  - `3P%` possui nulos quando `3PA == 0`. Imputar com `0.0`.
  - `2P%` possui nulos quando `2PA == 0`. Imputar com `0.0`.
  - `FG%` e `eFG%` possuem nulos quando `FGA == 0`. Imputar com `0.0`.

### 2. Tratamento de Jogadores Transferidos (`TOT`)
Para prevenir duplicidade e vazamento de dados (*data leakage*):
1. Identificar jogadores que possuem mais de uma linha no dataset.
2. Manter apenas a linha consolidada com `Tm == 'TOT'`.
3. Descartar as linhas parciais desses jogadores em times específicos.
4. Para jogadores não transferidos, manter a linha original do seu time.

### 3. Codificação de Variáveis (Encoding)
- **Target (`Performance`)**:
  - `Good` -> `1.0`
  - `Bad` -> `0.0`
- **Posição (`Pos`)**:
  - Converter via One-Hot Encoding manual para 5 posições clássicas: `Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`.
  - Caso um jogador possua posição composta (ex: `SF-PF`), associar à primária.
- **Atributos de Identificação**:
  - `Player` e `Tm` devem ser desconsiderados como entradas diretas da rede neural para evitar memorização espúria.

### 4. Divisão Estratificada (Train/Test Split)
Devido ao desbalanceamento de ~8.3% de `Good`:
1. Separar os índices dos exemplos positivos (`Good`) e negativos (`Bad`).
2. Embaralhar ambos os grupos utilizando um gerador pseudo-aleatório com seed fixa (`Random.new(42)`).
3. Selecionar 80% dos positivos e 80% dos negativos para Treino.
4. O restante (20% de cada) compõe o conjunto de Teste.
5. Concatenar e re-embaralhar cada conjunto isoladamente.

### 5. Normalização dos Dados
Calcular os parâmetros de escala **estritamente sobre o conjunto de treino** e aplicar a ambos:
- **Min-Max Scaling**:
  $$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$
  Para colunas constantes ($x_{max} == x_{min}$), fixar $x' = 0.0$.
- **Padronização Z-score** (alternativa):
  $$x' = \frac{x - \mu}{\sigma}$$
  Se $\sigma == 0$, fixar $x' = 0.0$.

## Validação
- O conjunto de treino e teste não devem possuir nenhuma interseção de instâncias.
- A proporção de `Good` / `Bad` no treino e teste deve ser estatisticamente idêntica (~8.3% a 8.5%).
- Todos os atributos de entrada numéricos devem estar estritamente no intervalo $[0.0, 1.0]$ (ou média 0, desvio 1).
