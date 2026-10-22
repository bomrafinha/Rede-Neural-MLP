# Análise Sequencial Detalhada e Plano de Implementação — Rede Neural MLP

**Projeto**: Previsão de Desempenho de Atletas da NBA via Perceptron Multicamadas (MLP)  
**Instituição**: Universidade de Caxias do Sul (UCS)  
**Integrantes do Grupo**:
- Izabelle Machado Bof
- João Pedro Corso de Oliveira
- Rafael Rossa  
**Tecnologia**: Ruby (Standard Library — Ruby 4.0.2 via rbenv)  
**Ambientes Alvo**: Linux (Kubuntu 26.04, Fedora 44) e Windows (10 e 11)  
*Consulte o guia completo de instalação em*: [`documentation/guia_instalacao_e_execucao.md`](guia_instalacao_e_execucao.md)  
**Restrição Mandatória**: Implementação manual de ponta a ponta sem frameworks ou bibliotecas externas de Machine Learning.

---

## 1. Visão Geral e Contextualização do Problema

O objetivo deste projeto é desenvolver, treinar e avaliar uma Rede Neural Artificial do tipo Perceptron Multicamada (Multi-Layer Perceptron — MLP) construída **do zero absoluto em Ruby**, com o propósito de classificar o desempenho de jogadores de basquete da NBA a partir de suas estatísticas consolidadas de temporada.

A variável-alvo a ser prevista é o rótulo categórico binário **`Performance`**:
- **`Good`**: Atletas de nível All-Star ou de altíssimo impacto (pontuadores dominantes, minutagem alta, eficiência consolidada).
- **`Bad`**: Atletas com minutagem restrita, bancários, jogadores de rotação periférica ou baixo volume ofensivo.

### Restrições Rígidas do Projeto (Conforme Diretrizes do Professor em Sala)
- ✅ **Permitido**: Biblioteca padrão do Ruby (`csv`, `json`, `matrix`, `fileutils`, `Math`) para carregamento, sanitização, normalização e visualizações.
- ⛔ **Proibido**: Qualquer gem ou biblioteca especializada de Machine Learning (como `torch-rb`, `tensorflow`, `rumale`, `scikit-learn` via pycall, `ruby-dnn`, etc.).
- ⛔ **Proibido**: Bibliotecas prontas para cálculo de métricas ou backpropagation. Toda a lógica de somatório, função de ativação, derivadas, erro, retropropagação e matriz de confusão deve ser programada de forma artesanal.

---

## 2. Diagnóstico e Auditoria Minuciosa do Dataset NBA (`dataset.csv`)

A inspeção detalhada do arquivo `documentation/dataset.csv` revelou peculiaridades estruturais críticas que precisam ser tratadas no pipeline:

```text
Total de registros brutos: 624 linhas
Total de colunas: 31 atributos
Distribuição da variável-alvo (Performance):
  - "Bad":  570 instâncias (91,64%)
  - "Good":  52 instâncias ( 8,36%)
  - Nulos:    2 instâncias (linha 218 e linha 462)
```

### 2.1. O Desafio Central: Desbalanceamento Severo de Classes
- Há uma disparidade de mais de **10 para 1** entre classes negativas e positivas.
- **A Armadilha da Acurácia Ilusória**: Um modelo ingênuo que sempre preveja `Bad` para qualquer entrada atingirá **91,64% de acurácia**, mas terá **0% de utilidade prática** (Recall = 0% para `Good`).
- **Diretriz de Modelagem**: O sucesso do projeto será julgado por **Recall**, **Precisão**, **F1-Score** e pela correta calibração do **limiar de decisão (threshold)**.

### 2.2. O Problema das Transferências (`Tm == 'TOT'`) e Risco de Vazamento de Dados (*Data Leakage*)
- Na NBA, atletas transferidos entre franquias no meio da temporada possuem múltiplos registros no Basketball-Reference:
  - 1 registro com a sigla `TOT` (Total consolidado da temporada);
  - 1 registro específico para cada time em que atuou.
- **Auditoria**: Foram encontrados **57 jogadores com duplicidade de linhas** (ex: *Nickeil Alexander-Walker* possui 3 linhas: TOT, UTA e MIN).
- **Risco**: Se esses dados não forem filtrados, o mesmo atleta pode estar presente tanto no conjunto de treino quanto no de teste, gerando um vazamento de dados grave e métricas superestimadas artificialmente.
- **Solução Padronizada**: Manter exclusivamente a linha consolidada (`TOT`) para atletas transferidos e descartar suas linhas parciais. Para atletas que não foram transferidos, manter seu registro original.

### 2.3. Registros Anômalos Identificados
1. **Linha 218**: Linha completamente nula (todos os campos vazios, exceto `FG%.1` = "0,000").
   - *Ação*: Exclusão imediata.
2. **Linha 462 (Kristaps Porziņģis)**: Atleta com estatísticas de elite (PTS = 22.8, TRB = 8.6, BLK = 1.5, MP = 32.6), porém com `Performance` ausente (`nil`).
   - *Ação*: Remover do conjunto de treino/teste de classificação ou imputar como `Good` com justificativa explícita no relatório acadêmico.

### 2.4. Colunas Duplicadas e Inconsistências de Tipagem
- **Coluna `FG%.1`**: Duplicata exata de `FG%`, porém formatada no padrão brasileiro com vírgula decimal (ex: `"0,482"` vs `0.482`).
   - *Ação*: Descartar `FG%.1` e manter `FG%`.
- **Divisões por Zero em Atributos Percentuais**:
  - `FT%` possui 52 registros nulos quando `FTA == 0` (jogador não arremessou lances livres).
  - `3P%` possui 28 registros nulos quando `3PA == 0`.
  - `2P%` possui 9 registros nulos quando `2PA == 0`.
  - `FG%` e `eFG%` possuem 4 registros nulos quando `FGA == 0`.
   - *Ação*: Imputar `0.0` para essas porcentagens, pois se não houve arremessos, o aproveitamento efetivo é zero.

---

## 3. Arquitetura Modular do Código em Ruby

O projeto será estruturado de forma desacoplada dentro de convenções consagradas:

```text
Rede-Neural-MLP/
├── mlp_engine/                  # Motor da Rede Neural em Ruby (Standard Library)
│   ├── bin/
│   │   ├── run_audit.rb         # Script rápido de inspeção do dataset
│   │   ├── train.rb             # Execução principal do pipeline de treinamento
│   │   └── evaluate.rb          # Avaliação detalhada de modelo treinado
│   ├── lib/
│   │   ├── data/
│   │   │   ├── cleaner.rb       # Filtro TOT, remoção de nulos e descarte de colunas
│   │   │   ├── encoder.rb       # One-Hot Encoding de Pos e codificação de target
│   │   │   ├── normalizer.rb    # Min-Max Scaling puro calculado no treino
│   │   │   └── splitter.rb      # Divisão estratificada (Stratified Train/Test Split)
│   │   ├── mlp/
│   │   │   ├── network.rb       # Gerenciador da rede neural (ciclo forward, backward, train)
│   │   │   ├── layer.rb         # Representação de camada de neurônios
│   │   │   ├── activations.rb   # Sigmoide, ReLU, Tanh e suas derivadas
│   │   │   ├── losses.rb        # Erro Quadrático Médio (MSE) e Binary Cross-Entropy
│   │   │   └── optimizers.rb    # Descida do Gradiente Estocástica (SGD) e Mini-Batch
│   │   └── evaluation/
│   │       ├── confusion_matrix.rb  # Cálculo manual de TP, FP, TN, FN
│   │       ├── metrics.rb       # Acurácia, Precisão, Recall, F1-Score
│   │       ├── threshold_tuner.rb # Otimizador de limiar para classes desbalanceadas
│   │       └── reporter.rb      # Relatórios formatados e exportador
│   └── test/
│       ├── data_test.rb         # Validação do pipeline de dados
│       ├── math_test.rb         # Teste numérico das ativações, derivadas e perdas
│       └── mlp_test.rb          # Teste de convergência da rede em problemas sintéticos (XOR)
├── output/                      # Pasta compartilhada na raiz (CSVs e JSONs para a interface)
│   ├── historico_treinamento.csv # Época, loss de treino, loss de validação, acurácia
│   ├── metricas_finais.json     # Métricas consolidadas e matriz de confusão
│   ├── predicoes_jogadores.csv  # Predições individuais dos atletas
│   ├── modelo_treinado.json     # Pesos, biases e parâmetros de normalização serializados
│   └── execution.log            # Registro operacional completo e diagnóstico de falhas
├── dashboard/                   # Aplicação visual independente em Ruby on Rails + Tailwind (futura)
├── documentation/               # Documentação acadêmica, guias e dataset
│   ├── Definicao.md             # Especificação original do trabalho acadêmico
│   ├── dataset.csv              # Base de dados oficial da NBA
│   ├── guia_instalacao_e_execucao.md # Guia completo para Kubuntu, Fedora e Windows
│   └── analise_sequencial_detalhada_mlp.md # Este documento de planejamento
├── .agents/                     # Antigravity Skills e Rules
├── .github/                     # Instruções para GitHub Copilot
├── .vscode/                     # Configurações de workspace e tasks do VS Code
├── AGENTS.md                    # Diretrizes universais de agentes
├── GEMINI.md                    # Instruções Antigravity/Gemini
└── README.md                    # Apresentação do projeto e manual de execução
```

---

## 4. Detalhamento Sequencial Micro-Granular das Etapas

Abaixo estão descritas todas as micro-tarefas necessárias, com suas respectivas entradas, saídas, fórmulas e critérios de aceitação.

```mermaid
flowchart TD
    A[Dataset CSV Bruto] --> B[Sanitização e Filtro TOT]
    B --> C[Tratamento de Nulos e Tipagem]
    C --> D[One-Hot Encoding de Pos e Target]
    D --> E[Divisão Estratificada 80/20]
    E --> F[Normalização Min-Max baseada no Treino]
    F --> G[MLP Feedforward]
    G --> H[Cálculo da Função de Perda BCE/MSE]
    H --> I[Retropropagação Backpropagation]
    I --> J[Atualização de Pesos Gradient Descent]
    J --> K[Convergência de Treinamento]
    K --> L[Inferência no Conjunto de Teste]
    L --> M[Calibração de Limiar de Decisão]
    M --> N[Matriz de Confusão e Métricas Manuais]
    N --> O[Relatório Acadêmico e Apresentação]
```

---

### FASE 1: Preparação, Sanitização e Engenharia de Atributos (Data Wrangling)

#### Micro-Etapa 1.1: Parser Manual de CSV com Sanitização de Cabeçalhos
- **Descrição**: Ler o arquivo `documentation/dataset.csv` utilizando a biblioteca padrão `CSV` do Ruby, mapeando os cabeçalhos originais e eliminando espaços em branco supérfluos.
- **Entrada**: Arquivo `documentation/dataset.csv`.
- **Saída**: Array de Hashes ou objetos estruturados contendo as linhas brutas.
- **Critério de Aceitação**: Carregar com sucesso as 624 linhas sem erro de encoding (UTF-8).

#### Micro-Etapa 1.2: Eliminação de Coluna Redundante (`FG%.1`)
- **Descrição**: Descartar a coluna `FG%.1`, mantendo a coluna `FG%` que já possui notação decimal padrão com ponto.
- **Critério de Aceitação**: O dataset resultante deve ter exatamente 30 colunas ativas.

#### Micro-Etapa 1.3: Exclusão de Linhas Anômalas e Nulas
- **Descrição**: Identificar e descartar a linha 218 (totalmente vazia) e a linha 462 (Kristaps Porziņģis sem target preenchido).
- **Critério de Aceitação**: O total de registros válidos deve ser exatamente **622 instâncias** (570 `Bad` e 52 `Good`).

#### Micro-Etapa 1.4: Resolução de Transferências (`Tm == 'TOT'`)
- **Descrição**: Para os 57 jogadores que possuem múltiplos registros, reter unicamente a linha cujo time seja `TOT`. Descartar os registros parciais por equipe. Para atletas não transferidos, manter o registro da equipe única.
- **Entrada**: 622 instâncias válidas.
- **Saída**: Dataset deduplicado a nível de atleta (aproximadamente 539 atletas únicos).
- **Critério de Aceitação**: Não deve existir nenhum nome de atleta duplicado no dataset final.

#### Micro-Etapa 1.5: Imputação Contextual de Valores Nulos
- **Descrição**: Nas colunas de aproveitamento (`FG%`, `3P%`, `2P%`, `eFG%`, `FT%`), onde o valor for `nil` em decorrência de zero tentativas (`FGA=0`, `3PA=0`, `FTA=0`), imputar o valor numérico `0.0`.
- **Critério de Aceitação**: Nenhuma coluna estatística numérica deve conter valores `nil` ou strings vazias após essa etapa.

#### Micro-Etapa 1.6: Separação de Identificadores e One-Hot Encoding da Posição (`Pos`)
- **Descrição**:
  - Isolar o atributo descritivo `Player` e `Tm` para uso apenas em relatórios (não alimentar a rede com nomes para evitar memorização espúria).
  - Transformar a coluna `Pos` (que contém PG, SG, SF, PF, C) em 5 variáveis binárias: `Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`.
  - Atletas com posições híbridas (ex: `SF-PF`) recebem 1 na posição primária.
- **Critério de Aceitação**: Criação exata das 5 colunas binárias ortogonais.

#### Micro-Etapa 1.7: Codificação Binária da Variável-Alvo (`Performance`)
- **Descrição**: Mapear a coluna categórica `Performance` para valores em ponto flutuante:
  - `Good` $\rightarrow 1.0$
  - `Bad` $\rightarrow 0.0$
- **Critério de Aceitação**: Vetor de targets composto exclusivamente por floats `1.0` e `0.0`.

#### Micro-Etapa 1.8: Divisão Estratificada Treino/Teste (Stratified Train-Test Split)
- **Descrição**:
  - Separar os índices das instâncias da classe 1 (`Good`) e da classe 0 (`Bad`).
  - Embaralhar cada subconjunto utilizando `Random.new(42)` para garantir repetibilidade.
  - Alocar 80% dos exemplos de `Good` e 80% dos exemplos de `Bad` para o conjunto de Treino (~431 instâncias).
  - Alocar os 20% restantes de cada classe para o conjunto de Teste (~108 instâncias).
  - Re-embaralhar internamente os conjuntos de treino e teste.
- **Critério de Aceitação**: Tanto o conjunto de treino quanto o de teste devem conter rigorosamente a mesma proporção de `Good` (~8,3% a 8,5%). Interseção nula entre treino e teste.

#### Micro-Etapa 1.9: Normalização Numérica dos Atributos (Min-Max Scaling)
- **Descrição**:
  - Para cada atributo numérico de entrada $j$, calcular o valor mínimo $x_{min, j}$ e o valor máximo $x_{max, j}$ **exclusivamente com base no conjunto de treino**.
  - Aplicar a fórmula de escala:
    $$x'_{ij} = \frac{x_{ij} - x_{min, j}}{x_{max, j} - x_{min, j}}$$
  - Se $x_{max, j} == x_{min, j}$, definir $x'_{ij} = 0.0$.
  - Transformar o conjunto de teste utilizando os parâmetros $x_{min}$ e $x_{max}$ obtidos no treino (nunca recomputar no teste).
- **Critério de Aceitação**: Todas as features de treino estarão no intervalo $[0.0, 1.0]$. Nenhuma contaminação estatística do conjunto de teste.

---

### FASE 2: Arquitetura e Modelagem Matemática da MLP em Ruby

#### Micro-Etapa 2.1: Estruturas de Dados Primitivas para Vetores e Matrizes
- **Descrição**: Implementar operações de álgebra linear básica utilizando `Array` nativo do Ruby:
  - Produto escalar (dot product): `vec_a.zip(vec_b).sum { |a, b| a * b }`.
  - Multiplicação matriz-vetor e soma de vetores.
- **Critério de Aceitação**: Passar em testes unitários de álgebra linear básica sem depender de bibliotecas externas.

#### Micro-Etapa 2.2: Modelagem das Camadas e Topologia da Rede
- **Descrição**:
  - Criar a classe `Layer` contendo matriz de pesos $W \in \mathbb{R}^{n_{out} \times n_{in}}$ e vetor de bias $b \in \mathbb{R}^{n_{out}}$.
  - Criar a classe `Network` permitindo empilhar camadas (ex: Camada de Entrada com ~28 neurônios, 1 Camada Oculta com 16 neurônios e Camada de Saída com 1 neurônio).
- **Critério de Aceitação**: Instanciar uma rede passando a topologia `[num_features, 16, 1]` e verificar a integridade dimensional de pesos e biases.

#### Micro-Etapa 2.3: Inicialização de Pesos com Critério Xavier/Glorot
- **Descrição**:
  - Implementar inicialização de Xavier para neurônios com ativação Sigmoide/Tanh:
    $$w_{ij} \sim \text{Uniforme}\left(-\sqrt{\frac{6}{n_{in} + n_{out}}}, \sqrt{\frac{6}{n_{in} + n_{out}}}\right)$$
  - Essa inicialização mantém a variância das ativações e dos gradientes constante ao longo das camadas, prevenindo saturação precoce da Sigmoide.
- **Critério de Aceitação**: Pesos gerados dentro do intervalo teórico com distribuição uniforme e média próxima de zero.

#### Micro-Etapa 2.4: Inicialização de Biases
- **Descrição**: Inicializar todos os biases com valor zero ou constante pequena positiva ($0.01$).
- **Critério de Aceitação**: Vetor de biases com dimensão $n_{out}$ preenchido corretamente.

#### Micro-Etapa 2.5: Implementação das Funções de Ativação e Derivadas
- **Descrição**:
  - **Sigmoide com Proteção Numérica**:
    $$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$$
    Implementar saturação contra estouro (`clamp(z, -500.0, 500.0)` antes de `Math.exp`).
  - **ReLU**:
    $$f(z) = \max(0, z), \quad f'(z) = \begin{cases} 1 & \text{se } z > 0 \\ 0 & \text{se } z \le 0 \end{cases}$$
  - **Tanh**:
    $$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \quad \tanh'(z) = 1 - \tanh^2(z)$$
- **Critério de Aceitação**: Testes unitários para valores extremos ($z = -1000$, $z = 0$, $z = 1000$) comprovando estabilidade numérica sem retorno de `NaN`.

#### Micro-Etapa 2.6: Implementação das Funções de Custo (Loss Functions)
- **Descrição**:
  - **Mean Squared Error (MSE)**:
    $$L_{MSE} = \frac{1}{2} (y - \hat{y})^2, \quad \frac{\partial L}{\partial \hat{y}} = (\hat{y} - y)$$
  - **Binary Cross-Entropy (BCE)**:
    $$L_{BCE} = -[y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon)]$$
    Com $\epsilon = 10^{-15}$ para evitar $\ln(0)$.
- **Critério de Aceitação**: Perda zero quando predição perfeita e perda elevada quando erro for máximo.

---

### FASE 3: Propagação Direta (Feedforward Engine)

#### Micro-Etapa 3.1: Cálculo da Combinação Linear ($z = W \cdot a_{in} + b$)
- **Descrição**: Para cada camada, calcular a soma ponderada das entradas somada ao bias do neurônio.
- **Critério de Aceitação**: Vetor linear $z$ de tamanho $n_{out}$ computado corretamente.

#### Micro-Etapa 3.2: Aplicação da Ativação e Armazenamento em Cache
- **Descrição**: Aplicar a função de ativação sobre o vetor $z$, gerando as ativações $a$. Armazenar $z$ e $a$ na instância da camada para reutilização imediata durante a retropropagação.
- **Critério de Aceitação**: Vetor $a$ contendo valores dentro do contradomínio da função (ex: $(0, 1)$ para Sigmoide).

#### Micro-Etapa 3.3: Propagação Sequencial Camada a Camada
- **Descrição**: O vetor de ativações $a^{(l-1)}$ da camada anterior é injetado como entrada da camada $l$, iterando da camada 1 até a camada final $L$.
- **Critério de Aceitação**: Dada uma entrada de teste, a rede produz um escalar $\hat{y} \in (0, 1)$ na camada de saída.

---

### FASE 4: Retropropagação (Backpropagation) e Regra da Cadeia

#### Micro-Etapa 4.1: Cálculo do Erro da Camada de Saída ($\delta^{(L)}$)
- **Descrição**: Aplicar a regra da cadeia para encontrar a derivada do erro em relação à entrada linear $z^{(L)}$ da camada de saída:
  $$\delta^{(L)} = \frac{\partial L}{\partial a^{(L)}} \cdot f'(z^{(L)})$$
  Para Sigmoide + MSE: $\delta^{(L)} = (\hat{y} - y) \cdot \hat{y}(1 - \hat{y})$.  
  Para Sigmoide + BCE: $\delta^{(L)} = \hat{y} - y$.
- **Critério de Aceitação**: O valor do delta de saída deve ter o mesmo sinal do erro residual.

#### Micro-Etapa 4.2: Retropropagação do Erro para as Camadas Ocultas ($\delta^{(l)}$)
- **Descrição**: Para cada camada oculta $l$ (do penúltimo nível até a primeira camada oculta), propagar o erro para trás:
  $$\delta_j^{(l)} = \left(\sum_{k=1}^{n^{(l+1)}} w_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'(z_j^{(l)})$$
- **Critério de Aceitação**: Vetores de deltas calculados para todas as camadas ocultas com dimensões correspondentes.

#### Micro-Etapa 4.3: Cálculo dos Gradientes em Relação aos Parâmetros
- **Descrição**:
  - Gradiente dos pesos: $\frac{\partial L}{\partial w_{ji}^{(l)}} = \delta_j^{(l)} \cdot a_i^{(l-1)}$
  - Gradiente dos biases: $\frac{\partial L}{\partial b_j^{(l)}} = \delta_j^{(l)}$
- **Critério de Aceitação**: Matriz de gradientes com dimensões idênticas às matrizes de pesos e biases da camada.

#### Micro-Etapa 4.4: Validação Matemática via Gradient Checking (Teste de Diferenças Finitas)
- **Descrição**: Implementar um teste unitário que compara o gradiente analítico obtido pelo backpropagation com a aproximação numérica:
  $$\frac{\partial L}{\partial w} \approx \frac{L(w + \epsilon) - L(w - \epsilon)}{2\epsilon}$$
- **Critério de Aceitação**: Erro relativo entre o gradiente analítico e numérico menor que $10^{-5}$.

---

### FASE 5: Otimização e Atualização dos Pesos

#### Micro-Etapa 5.1: Descida do Gradiente Estocástica (SGD)
- **Descrição**: Para cada exemplo de treino, atualizar imediatamente os pesos e biases após o passo de backpropagation:
  $$w_{ji} \leftarrow w_{ji} - \eta \frac{\partial L}{\partial w_{ji}}, \quad b_j \leftarrow b_j - \eta \frac{\partial L}{\partial b_j}$$
- **Critério de Aceitação**: Decréscimo consistente da perda após múltiplas iterações.

#### Micro-Etapa 5.2: Descida do Gradiente em Mini-Lotes (Mini-Batch Gradient Descent)
- **Descrição**: Acumular os gradientes de um subconjunto de exemplos (ex: batch size = 16 ou 32) antes de aplicar a atualização média nos parâmetros.
- **Critério de Aceitação**: Maior estabilidade na trajetória do gradiente em comparação com SGD puro.

#### Micro-Etapa 5.3: Decaimento de Taxa de Aprendizado (Learning Rate Decay)
- **Descrição**: Opcionalmente reduzir $\eta$ gradativamente conforme o número de épocas avança:
  $$\eta(t) = \frac{\eta_0}{1 + \gamma \cdot t}$$
- **Critério de Aceitação**: Suavização da oscilação dos pesos nas fases finais do treinamento.

---

### FASE 6: Loop de Treinamento, Monitoramento e Prevenção de Overfitting

#### Micro-Etapa 6.1: Embaralhamento por Época (Epoch Shuffle)
- **Descrição**: A cada nova época de treino, reordenar aleatoriamente as instâncias de treino para evitar ciclos viciosos no gradiente estocástico.
- **Critério de Aceitação**: Ordem distinta de apresentação dos dados em cada época.

#### Micro-Etapa 6.2: Histórico de Perda e Log em Terminal
- **Descrição**: A cada $K$ épocas (ex: a cada 10 épocas), calcular a perda média no conjunto de treino e no conjunto de teste/validação, exibindo uma linha formatada no console.
- **Critério de Aceitação**: Exibição clara no terminal da evolução da função de perda.

#### Micro-Etapa 6.3: Implementação de Early Stopping
- **Descrição**: Monitorar a perda no conjunto de teste. Se a perda no conjunto de teste não melhorar por $P$ épocas consecutivas (*patience*, ex: 30 épocas), interromper o treinamento e restaurar os melhores pesos salvos.
- **Critério de Aceitação**: Interrupção automática do treinamento antes do overfitting severo.

---

### FASE 7: Avaliação, Matriz de Confusão e Métricas Manuais

#### Micro-Etapa 7.1: Construção Manual da Matriz de Confusão
- **Descrição**: Implementar a lógica artesanal de contagem de classificações a partir de um limiar $\theta$:
  - Verdadeiro Positivo (TP): Real = 1, Previsto $\ge \theta$
  - Falso Positivo (FP): Real = 0, Previsto $\ge \theta$
  - Verdadeiro Negativo (TN): Real = 0, Previsto $< \theta$
  - Falso Negativo (FN): Real = 1, Previsto $< \theta$
- **Critério de Aceitação**: A soma $TP + FP + TN + FN$ deve ser exatamente igual ao total de exemplos de teste.

#### Micro-Etapa 7.2: Implementação Manual de Métricas Clássicas
- **Descrição**:
  - $\text{Acurácia} = \frac{TP + TN}{TP + FP + TN + FN}$
  - $\text{Precisão} = \frac{TP}{TP + FP}$ (com proteção: se $TP+FP == 0 \implies 0.0$)
  - $\text{Recall} = \frac{TP}{TP + FN}$ (com proteção: se $TP+FN == 0 \implies 0.0$)
  - $\text{F1-Score} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$ (se $\text{Precisão} + \text{Recall} == 0 \implies 0.0$)
- **Critério de Aceitação**: Fórmulas calculadas sem qualquer dependência externa, com proteção contra divisão por zero.

#### Micro-Etapa 7.3: Calibração de Limiar de Decisão (Threshold Tuning)
- **Descrição**:
  - Como a classe `Good` representa apenas ~8.3% do total, a saída da rede naturalmente se concentra em valores baixos (ex: entre 0.05 e 0.40).
  - Executar uma varredura de $\theta$ de $0.05$ até $0.90$ com passo de $0.05$.
  - Gerar tabela comparativa de Precisão, Recall e F1-Score para cada valor de limiar.
  - Selecionar o limiar ótimo que maximiza o F1-Score (geralmente entre 0.25 e 0.40 para esse problema).
- **Critério de Aceitação**: Identificação documentada do melhor limiar operacional.

---

### FASE 8: Ajuste de Hiperparâmetros (Grid Search Experimental)

#### Micro-Etapa 8.1: Planejamento da Grade de Experimentos
- **Descrição**: Definir os cenários de teste sistemático:
  1. **Taxa de Aprendizado ($\eta$)**: $[0.005, 0.01, 0.05, 0.1]$
  2. **Arquitetura da Camada Oculta**:
     - Configuração A: `[28, 8, 1]` (leve, menor risco de overfitting)
     - Configuração B: `[28, 16, 1]` (balanceada)
     - Configuração C: `[28, 16, 8, 1]` (duas camadas ocultas)
  3. **Função de Ativação Oculta**: Sigmoide vs ReLU
  4. **Número de Épocas**: 200, 500, 1000
- **Critério de Aceitação**: Execução dos experimentos mantendo a mesma semente de partição para comparação justa.

#### Micro-Etapa 8.2: Consolidação dos Resultados em Tabela Comparativa
- **Descrição**: Registrar em formato Markdown os resultados de Loss final, Acurácia, Recall e F1 de cada combinação.
- **Critério de Aceitação**: Tabela comparativa clara evidenciando o melhor modelo encontrado.

---

### FASE 9: Interpretação de Resultados e Importância das Variáveis

#### Micro-Etapa 9.1: Análise de Magnitude dos Pesos Sinápticos da Camada de Entrada
- **Descrição**: Para cada feature de entrada $i$, calcular a soma dos valores absolutos dos pesos que conectam essa feature aos neurônios da primeira camada oculta:
  $$I_i = \sum_{j=1}^{n_{hidden}} |w_{ji}^{(1)}|$$
- **Critério de Aceitação**: Ranking ordenado das features com maior peso médio na rede.

#### Micro-Etapa 9.2: Análise de Sensibilidade por Perturbação de Features
- **Descrição**: Para cada atributo numérico, aplicar uma pequena perturbação no valor de entrada e medir o impacto na probabilidade final $\hat{y}$ da classe `Good`.
- **Critério de Aceitação**: Identificação dos atributos de maior impacto (ex: `PTS`, `MP`, `FG%`, `USG`).

#### Micro-Etapa 9.3: Conexão das Descobertas com a Realidade da NBA
- **Descrição**: Analisar se os jogadores classificados como `Good` pelo modelo correspondem às estrelas da liga (ex: Giannis Antetokounmpo, Bam Adebayo, Devin Booker) e explicar eventuais falsos positivos ou falsos negativos.
- **Critério de Aceitação**: Discussão crítica e aprofundada para o relatório acadêmico.

---

### FASE 10: Visualização, Relatório Acadêmico e Apresentação

#### Micro-Etapa 10.1: Exportação de Histórico de Treinamento em CSV
- **Descrição**: Gravar o progresso de cada época (época, perda de treino, perda de validação, acurácia de treino, acurácia de validação) em um arquivo estruturado `output/historico_treinamento.csv`. Isso permite carregar e plotar os dados externamente de maneira descomplicada e independente.
- **Critério de Aceitação**: Arquivo CSV gerado a cada ciclo de treino completo com formato tabular consistente.

#### Micro-Etapa 10.2: Interface Visual Separada (Fase Pós-100% Funcional) com File Observer
- **Descrição**: Desenvolvida em uma pasta separada na raiz (`dashboard/`) utilizando Ruby on Rails + TailwindCSS (local). A aplicação contará com um **File Observer / Monitor de Arquivos**:
  - Monitora a pasta compartilhada `output/` para detectar quando novos treinamentos são concluídos ou novos arquivos gerados (`historico_treinamento.csv`, `metricas_finais.json`, `predicoes_jogadores.csv`).
  - Atualiza automaticamente os gráficos, cards e tabelas na tela via Turbo Streams ou Stimulus sem necessidade de recarregamento manual pelo usuário.
- **Critério de Aceitação**: Diretório dedicado e independente para a camada visual com sincronização reativa em tempo real com `output/`.

#### Micro-Etapa 10.3: Relatório Descritivo Final em Markdown (`relatorio_final.md`)
- **Descrição**: Redigir o documento de entrega acadêmica contendo os 5 itens exigidos pelo professor na especificação:
  1. Preparação e Pré-processamento dos Dados;
  2. Implementação do Modelo MLP;
  3. Treinamento e Curvas de Convergência;
  4. Avaliação e Ajuste de Hiperparâmetros (Matriz de Confusão, Acurácia, Precisão, Recall, F1);
  5. Interpretação, Importância das Variáveis e Conclusão.
- **Localização**: `documentation/relatorio_final.md` (diagramado em Markdown para fácil conversão em PDF ou Word).
- **Critério de Aceitação**: Relatório completo cobrindo todos os critérios de avaliação da disciplina.

#### Micro-Etapa 10.4: Roteiro para Apresentação Oral de Slides (`roteiro_apresentacao_slides.md`)
- **Descrição**: Elaborar um documento com o roteiro estruturado em tópicos e minutos para orientar os integrantes (Izabelle, João Pedro e Rafael) durante a apresentação oral em aula.
- **Localização**: `documentation/roteiro_apresentacao_slides.md`.
- **Critério de Aceitação**: Guia slide-a-slide com pontos-chave, gráficos de apoio e divisão de falas.

---

## 5. Cronograma Recomendado de Desenvolvimento

| Etapa | Foco Principal | Tempo Estimado |
| :--- | :--- | :--- |
| **Etapa 1** | Ingestão, Filtro TOT, Tratamento de Nulos e Split Estratificado | 1 a 2 dias |
| **Etapa 2** | Motor Matemático da MLP (Forward, Ativações, Backprop e Testes XOR) | 2 a 3 dias |
| **Etapa 3** | Treinamento com Dataset NBA, Ajuste de Limiar e Métricas | 1 a 2 dias |
| **Etapa 4** | Grid Search de Hiperparâmetros e Interpretação das Variáveis | 1 dia |
| **Etapa 5** | Visualizações em Terminal/HTML e Relatório Descritivo para Apresentação | 1 a 2 dias |

---

## 6. Checklist de Validação Final

- [ ] Todas as operações de cálculo matricial rodam em Ruby nativo (Standard Library).
- [ ] O arquivo `dataset.csv` é lido sem erros e os 57 jogadores transferidos são tratados via `Tm == 'TOT'`.
- [ ] Os dados de teste nunca vazam para a etapa de treino nem para o cálculo dos limites de normalização.
- [ ] O gradiente analítico da rede é verificado por teste de diferenças finitas.
- [ ] A matriz de confusão e métricas (Recall, Precisão, F1) são calculadas artesanalmente.
- [ ] O limiar de decisão é calibrado especificamente para lidar com o desbalanceamento de ~8,3% de positivos.
- [ ] O relatório acadêmico aborda os 5 itens obrigatórios e está pronto para apresentação em aula.
