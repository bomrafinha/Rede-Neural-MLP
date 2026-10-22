# AGENTS.md — Diretrizes e Instruções de Agente para o Projeto Rede Neural MLP (Ruby Puro)

Este documento define os princípios, padrões arquiteturais e restrições operacionais para agentes de IA (Antigravity, Copilot, Cursor, Windsurf, Claude Code, etc.) que atuam neste repositório.

---

## 1. Visão Geral do Projeto

- **Nome do Projeto**: Rede Neural MLP em Ruby Puro — Previsão de Desempenho de Jogadores da NBA.
- **Autoria / Integrantes**: Izabelle Machado Bof, João Pedro Corso de Oliveira, Rafael Rossa.
- **Instituição**: Universidade de Caxias do Sul (UCS).
- **Objetivo**: Implementar uma rede neural perceptron multicamada (Multi-Layer Perceptron - MLP) **do zero absoluto**, utilizando **exclusivamente Ruby puro** (Standard Library), sem o auxílio de bibliotecas ou frameworks externos de Machine Learning.
- **Problema de Negócio**: Classificação supervisionada binária de jogadores de basquete da NBA em categorias de desempenho: `Good` (alta performance / elite) vs `Bad` (desempenho padrão / banco / rotação curta).
- **Ambientes Alvo**: Linux (Kubuntu 26.04, Fedora 44 com `rbenv`) e Windows (10/11 nativo ou WSL2). Consulte [`documentation/guia_instalacao_e_execucao.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/guia_instalacao_e_execucao.md).
- **Pós-Processamento e Visual**: Histórico exportado em CSV para gráficos; interface visual dedicada a ser implementada em pasta separada após 100% da parte funcional concluída.

---

## 2. Regras de Ouro e Restrições Rígidas

### 2.1. NUNCA Utilizar Bibliotecas de Machine Learning
- ⛔ **Proibido terminantemente**: `torch-rb`, `tensorflow`, `scikit-learn`, `rumale`, `ruby-dnn`, `pycall`, `gemini-ai` ou qualquer gem equivalente que realize cálculos de redes neurais, treinamento ou métricas prontas.
- ✅ **Permitido**: Biblioteca padrão do Ruby (`csv`, `json`, `matrix`, `fileutils`, `mathn` ou pura matemática vetorial usando `Array` e `Math`).

### 2.2. Implementação Manual de Toda a Matemática
Toda a dinâmica da rede neural deve ser desenvolvida manualmente:
1. **Representação de camadas, pesos e biases**;
2. **Propagação direta (Feedforward)**: soma ponderada $z = W \cdot x + b$ e função de ativação $a = f(z)$;
3. **Funções de ativação e suas derivadas**: Sigmoide, Tanh, ReLU;
4. **Função de custo (Loss)**: Erro Quadrático Médio (MSE) e/ou Entropia Cruzada Binária (BCE);
5. **Retropropagação (Backpropagation)**: cálculo dos deltas via regra da cadeia;
6. **Otimização**: Atualização dos gradientes por Descida do Gradiente Estocástica (SGD) ou Mini-batch;
7. **Métricas de Avaliação**: Matriz de confusão manual, Acurácia, Precisão, Recall e F1-Score calculados por fórmulas primitivas.

### 2.3. Cuidados Críticos com o Dataset NBA
- **Desbalanceamento Severo**: O dataset possui aproximadamente 52 instâncias `Good` (~8.3%) contra 570 `Bad` (~91.7%).
  - Acurácia pura é uma métrica enganosa. Priorizar sempre **Recall**, **Precisão**, **F1-Score** e ajuste de limiar (threshold tuning).
- **Vazamento de Dados (Data Leakage) por Jogadores Transferidos**:
  - Jogadores trocados no meio da temporada possuem linhas individuais por time e uma linha consolidada com `Tm == 'TOT'`.
  - Nunca permitir que o mesmo jogador tenha dados em treino e teste simultaneamente. A regra padrão é utilizar apenas as linhas `Tm == 'TOT'` para jogadores transferidos.
- **Valores Nulos e Formatação Mista**:
  - Existem colunas com formatação brasileira (vírgula como decimal, ex: `FG%.1`) e divisões por zero que geram nulos (ex: `FT%` quando `FTA == 0`). O pipeline de dados deve tratar isso explicitamente.

---

## 3. Padrões de Código e Arquitetura do Repositório

O repositório é desacoplado em módulos independentes na raiz:
- **`mlp_engine/`**: Subpasta dedicada ao motor de Rede Neural em Ruby Puro:
  - `mlp_engine/lib/mlp/`: Modelos matemáticos da rede (`Network`, `Layer`, `Neuron`, `Activations`, `Losses`).
  - `mlp_engine/lib/data/`: Pipeline de dados (`Cleaner`, `Encoder`, `Normalizer`, `Splitter`).
  - `mlp_engine/lib/evaluation/`: Avaliação e métricas (`ConfusionMatrix`, `Metrics`, `Reporter`).
  - `mlp_engine/bin/`: Scripts executáveis (`train.rb`, `evaluate.rb`).
  - `mlp_engine/test/`: Testes unitários com Ruby puro sem frameworks externos.
- **`output/`**: Pasta compartilhada na raiz do projeto onde o motor gera os CSVs e JSONs consumidos pela camada visual (`historico_treinamento.csv`, `metricas_finais.json`, `predicoes_jogadores.csv`).
- **`dashboard/` (ou `web_dashboard/`)**: Aplicação visual futura independente em Ruby on Rails + TailwindCSS (local), dedicada unicamente a ler os resultados de `output/`.

### 3.1. Performance e Eficiência Numérica
- Em Ruby, iterações excessivas em loops aninhados podem ser lentas. Utilize operações vetorizadas eficientes em `Array#map`, `Array#zip` e `inject(:+)`.
- Adicione pequenas constantes ($\epsilon = 10^{-15}$) em cálculos logarítmicos e divisões para prevenir `NaN` e `Infinity`.

### 3.2. Reprodutibilidade
- Toda inicialização pseudo-aleatória deve aceitar uma semente (`seed`) configurável (ex: `Random.new(42)`).

---

## 4. Comandos e Workflows Comuns

- **Verificar versão do Ruby no ambiente**:
  ```bash
  ruby -v
  ```
- **Executar a suíte de testes do motor MLP**:
  ```bash
  ruby -Imlp_engine/lib mlp_engine/test/test_suite.rb
  ```
- **Executar pipeline de treinamento**:
  ```bash
  ruby mlp_engine/bin/train.rb
  ```

---

## 5. Integração com Antigravity e VSCode

- Antigravity Skills estão localizadas em `.agents/skills/`.
- Regras de escopo estão em `.agents/rules/`.
- Configurações para VSCode estão em `.vscode/` e `.github/copilot-instructions.md`.
