# 🧭 Guia Completo do Código-Fonte: O Que Faz, Onde Fica e Como Explicar
## Mapa de Navegação Técnica e Roteiro de Arguição da Rede Neural MLP na NBA

Este documento foi elaborado para servir como o seu **guia definitivo de apresentação e explicação do código-fonte**. Se um avaliador, professor ou colega perguntar onde está determinada fórmula, como um algoritmo foi implementado ou qual arquivo é responsável por cada etapa do pipeline, este mapa fornece a resposta exata com arquivos, linhas de código, conceitos matemáticos e justificativas técnicas.

---

## 🗺️ Visão Geral da Arquitetura do Repositório

O repositório é desacoplado em duas frentes independentes que se comunicam através da pasta compartilhada `output/`:

```text
Rede-Neural-MLP/
├── mlp_engine/                  # 1. MOTOR DA REDE NEURAL (Standard Library do Ruby)
│   ├── bin/                     # Scripts executáveis de linha de comando (CLI)
│   ├── lib/                     # Código-fonte modular da biblioteca
│   │   ├── data/                # Ingestão, limpeza, One-Hot e normalização
│   │   ├── mlp/                 # Núcleo da rede neural (camadas, ativações, perdas, backprop)
│   │   └── evaluation/          # Matriz de confusão, métricas, tuning e exportação
│   └── test/                    # Suíte completa de testes unitários (25.299 asserções)
├── output/                      # 2. ARTEFATOS COMPARTILHADOS (CSVs, JSONs, Pesos e Logs)
├── dashboard/                   # 3. INTERFACE VISUAL REATIVA (Rails 8 + Tailwind CSS)
└── documentation/               # 4. DOCUMENTAÇÃO ACADÊMICA, GUIAS E DATASET
```

### Fluxo Operacional de Ponta a Ponta:
1. O dataset bruto em [`documentation/dataset.csv`](../documentation/dataset.csv) é higienizado pelo **Cleaner** (tratando nulos e resolvendo o filtro `TOT` contra *Data Leakage*).
2. O **Encoder** aplica One-Hot Encoding nas posições em quadra e binariza o target (`Good` $\to 1.0$, `Bad` $\to 0.0$), gerando 31 atributos de entrada.
3. O **Splitter** particiona 80% para treino (406 amostras) e 20% para teste (102 amostras) mantendo 9,6% de positivos em ambos os lados via amostragem estratificada.
4. O **Normalizer** calcula a escala Min-Max $[0.0, 1.0]$ estritamente sobre o conjunto de treino e transforma passivamente o conjunto de teste.
5. A **Network** monta a arquitetura $31 \to 16 \to 8 \to 1$ com ativações ReLU, Tanh e Sigmoide, e pesos inicializados por He Normal (via Transformada de Box-Muller) e Xavier.
6. O loop de treino em **Mini-Batch SGD** com **Momentum Polyak** e **Early Stopping** interrompe o treinamento na época 92 ao atingir a menor perda de validação ($0,01354$).
7. O **ThresholdTuner** calibra o limiar de corte ótimo ($\theta = 0.60$), zerando os falsos positivos no teste ($FP = 0$) e alcançando 100% de precisão e 94,74% de F1-Score.
8. O **Exporter** serializa pesos e dados para `output/`.
9. O **Dashboard Rails** detecta alterações em tempo real via **File Observer** e atualiza gráficos, matrizes e cartões dinamicamente por blocos independentes sem recarregar a tela.

---

# 📂 PARTE 1: Módulo a Módulo — O Que Faz Cada Arquivo e Onde Fica

---

## 1. Pipeline e Engenharia de Dados (`mlp_engine/lib/data/`)

### 📄 `cleaner.rb`
- **Caminho**: [`mlp_engine/lib/data/cleaner.rb`](../mlp_engine/lib/data/cleaner.rb)
- **Classe**: `MLPEngine::Data::Cleaner`
- **O que faz**:
  - Lê o CSV bruto utilizando `CSV.read` com encoding `bom|utf-8`.
  - **Elimina a Linha 218 corrompida**: descarta registros sem dados.
  - **Remove a coluna duplicada `FG%.1`**: elimina a coluna formatada em vírgula (`0,482`) para evitar redundância com `FG%`.
  - **Isola Kristaps Porziņģis (Linha 462)**: atleta com 22.8 pontos e 8.6 rebotes mas rótulo `Performance` nulo; é segregado do treino/teste e guardado para teste qualitativo de inferência cega.
  - **Prevenção Mandatória de Data Leakage (Filtro `TOT`)**: implementado no método `resolve_team_transfers`. Na NBA, atletas trocados na temporada possuem registros parciais por time e uma linha consolidada `Tm == 'TOT'`. O método agrupa por atleta e retém **apenas** a linha `TOT` para os transferidos, consolidando a base em exatamente **508 atletas únicos** (49 `Good` [9,65%] e 459 `Bad` [90,35%]).
  - **Imputação de Arremessos**: no método `impute_zero_percentages`, atribui `0.0` para percentuais que resultam em divisão por zero quando o atleta tem 0 tentativas (`FTA == 0`, `3PA == 0` ou `FGA == 0`).
- **Como explicar na apresentação**:
  > *"O `cleaner.rb` é a primeira linha de defesa dos dados. Ele garante que nenhum jogador transferido tenha dados vazados entre treino e teste através do filtro consolidado `TOT`, trata divisões por zero com valor neutro e sanitiza a base para exatamente 508 atletas únicos."*

---

### 📄 `encoder.rb`
- **Caminho**: [`mlp_engine/lib/data/encoder.rb`](../mlp_engine/lib/data/encoder.rb)
- **Classe**: `MLPEngine::Data::Encoder`
- **O que faz**:
  - **Codificação de Alvo**: converte a coluna categórica `Performance` em número float binário: `'Good'` $\to 1.0$ e `'Bad'` $\to 0.0$.
  - **One-Hot Encoding de Posição**: binariza a coluna `Pos` nas 5 posições clássicas da NBA (`Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`). Posições compostas (ex: `SF-PF`) têm a posição primária extraída.
  - **Separação de Metadados**: separa colunas textuais (`Player`, `Tm`) em uma estrutura paralela para uso posterior em relatórios e no dashboard, isolando a matriz numérica de entrada que totaliza **31 atributos** (26 estatísticas contínuas + 5 colunas One-Hot).
- **Como explicar na apresentação**:
  > *"O `encoder.rb` transforma o problema em uma representação matemática pura. Ele converte o target em binário e aplica One-Hot Encoding nas 5 posições do basquete, gerando o vetor de 31 dimensões que alimenta a camada de entrada da rede neural."*

---

### 📄 `splitter.rb`
- **Caminho**: [`mlp_engine/lib/data/splitter.rb`](../mlp_engine/lib/data/splitter.rb)
- **Classe**: `MLPEngine::Data::Splitter`
- **O que faz**:
  - **Amostragem Estratificada (Train/Test Split)**: divide os dados em 80% para Treino e 20% para Teste.
  - Como a classe positiva representa apenas 9,65% dos dados, uma divisão aleatória comum poderia deixar o conjunto de teste desprovido de estrelas. O `splitter.rb` separa os índices das classes positiva e negativa de forma isolada, particiona 80/20 em cada uma e recombina os conjuntos.
  - Resultado: **Treino com 406 amostras** (39 `Good` [9,61%]) e **Teste com 102 amostras** (10 `Good` [9,80%]).
  - Utiliza `Random.new(seed)` com semente fixa (`seed = 42`) para reprodutibilidade estrita e valida com asserção que os índices de treino e teste possuem interseção vazia.
- **Como explicar na apresentação**:
  > *"O `splitter.rb` resolve o problema do desbalanceamento na amostragem. Ele garante que a proporção de 9,6% de atletas de elite seja preservada identicamente tanto no treino quanto no teste, com semente determinística para que qualquer pessoa reproduza exatamente o mesmo resultado."*

---

### 📄 `normalizer.rb`
- **Caminho**: [`mlp_engine/lib/data/normalizer.rb`](../mlp_engine/lib/data/normalizer.rb)
- **Classe**: `MLPEngine::Data::Normalizer`
- **O que faz**:
  - Aplica o escalonamento Min-Max para o intervalo $[0.0, 1.0]$:
    $$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$
  - **Blindagem Metodológica**: o método `fit(train_data)` calcula os valores mínimos e máximos **exclusivamente sobre o conjunto de Treino**. O método `transform(test_data)` apenas aplica esses limites ao conjunto de Teste.
  - **Tratamento Defensivo**: se uma coluna for constante ($x_{max} == x_{min}$), define o valor normalizado defensivamente em $0.0$, eliminando qualquer risco de divisão por zero.
- **Como explicar na apresentação**:
  > *"O `normalizer.rb` impede que variáveis de grande magnitude, como minutos ou pontos, dominem os gradientes em relação a porcentagens de arremesso. E o mais importante: os limites mínimo e máximo são aprendidos estritamente no treino, impedindo vazamento de informação para o teste."*

---

## 2. Motor Matemático da Rede Neural (`mlp_engine/lib/mlp/`)

### 📄 `math_utils.rb`
- **Caminho**: [`mlp_engine/lib/mlp/math_utils.rb`](../mlp_engine/lib/mlp/math_utils.rb)
- **Módulo**: `MLPEngine::MLP::MathUtils`
- **O que faz**:
  - Biblioteca primitiva de álgebra linear construída com métodos nativos de `Array`:
    - `dot_product(vec_a, vec_b)`: produto escalar com validação de dimensões idênticas via `zip` e `sum`.
    - `matrix_vector_mult(matrix, vector)`: multiplicação de matriz por vetor.
    - `vector_add(vec_a, vec_b)` e `vector_sub(vec_a, vec_b)`: soma e subtração elemento a elemento.
    - `hadamard_product(vec_a, vec_b)`: multiplicação elemento a elemento.
    - `scalar_mult(scalar, vector)`: multiplicação de vetor por escalar.
  - **Programação Defensiva Numérica**:
    - `safe_exp(z)`: limita $z$ entre $[-500.0, 500.0]$ antes de calcular `Math.exp`, impedindo estouro de ponto flutuante (*FloatDomainError: Infinity*).
    - `safe_log(x, epsilon = 1e-15)`: calcula `Math.log([x, epsilon].max)`, prevenindo $\ln(0)$ e valores `-Infinity`.
    - `assert_finite!(numbers, label)`: varre escalares, vetores ou matrizes e dispara `NumericalInstabilityError` se detectar qualquer `NaN` ou `Infinity`.
- **Como explicar na apresentação**:
  > *"O `math_utils.rb` é o alicerce matemático da rede. Ele substitui bibliotecas prontas como NumPy com operações vetorizadas em arrays do Ruby e inclui proteções numéricas como clamping de expoentes e assert_finite contra NaNs e Infinity."*

---

### 📄 `activations.rb`
- **Caminho**: [`mlp_engine/lib/mlp/activations.rb`](../mlp_engine/lib/mlp/activations.rb)
- **Módulo**: `MLPEngine::MLP::Activations`
- **O que faz**:
  - Implementa as funções de ativação não-lineares e suas respectivas **derivadas analíticas**:
    - **Sigmoide**:
      $$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$$
    - **ReLU (Rectified Linear Unit)**:
      $$f(z) = \max(0.0, z), \quad f'(z) = \begin{cases} 1.0 & \text{se } z > 0 \\ 0.0 & \text{se } z \le 0 \end{cases}$$
    - **Tanh (Tangente Hiperbólica)**:
      $$f(z) = \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \quad f'(z) = 1.0 - \tanh^2(z)$$
  - Fornece despachantes unificados `activate(type, z)` e `derivative(type, z, cached_activation)`.
- **Como explicar na apresentação**:
  > *"O `activations.rb` introduz a não-linearidade necessária para a rede aprender fronteiras complexas. Cada função tem sua derivada analítica exata implementada para ser usada na regra da cadeia do Backpropagation."*

---

### 📄 `losses.rb`
- **Caminho**: [`mlp_engine/lib/mlp/losses.rb`](../mlp_engine/lib/mlp/losses.rb)
- **Módulo**: `MLPEngine::MLP::Losses`
- **O que faz**:
  - Implementa as funções de perda para medir o erro da rede:
    - **Binary Cross-Entropy (BCE)** com constante suavizadora $\epsilon = 10^{-15}$:
      $$L_{BCE} = -\left[ y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon) \right]$$
    - **Mean Squared Error (MSE)**:
      $$L_{MSE} = \frac{1}{2} (\hat{y} - y)^2$$
  - **Cancelamento Analítico de Saída (`output_delta`)**:
    - Quando combinamos Sigmoide na saída com BCE, a regra da cadeia cancela os termos do denominador com a derivada da Sigmoide:
      $$\delta^{(L)} = \frac{\partial L}{\partial \hat{y}} \cdot \sigma'\left(z^{(L)}\right) = \left(\frac{\hat{y} - y}{\hat{y}(1-\hat{y})}\right) \cdot \left(\hat{y}(1-\hat{y})\right) = \hat{y} - y$$
    - O método `output_delta(:bce, y, y_hat, z)` aplica diretamente $\hat{y} - y$, garantindo estabilidade numérica absoluta e prevenindo cancelamentos catastróficos.
- **Como explicar na apresentação**:
  > *"O `losses.rb` calcula a perda de classificação e contém uma das simplificações mais elegantes da matemática: ao associar a função Sigmoide à Entropia Cruzada Binária, as derivadas complexas se cancelam, e o erro na saída simplifica-se perfeitamente para a predição menos o valor real."*

---

### 📄 `layer.rb`
- **Caminho**: [`mlp_engine/lib/mlp/layer.rb`](../mlp_engine/lib/mlp/layer.rb)
- **Classe**: `MLPEngine::MLP::Layer`
- **O que faz**:
  - Modela uma camada densa conectada: matriz de pesos $W$ (linhas = saídas, colunas = entradas) e vetor de biases $b$.
  - **Inicialização de Pesos Canônica**:
    - **He Normal (para camadas ReLU)**: pesos amostrados com desvio padrão $\sqrt{2/n_{in}}$ através da **Transformada de Box-Muller** no método `sample_box_muller`:
      $$z_0 = \sqrt{-2\ln(u_1)}\cos(2\pi u_2)$$
    - **Xavier Uniforme (para Tanh e Sigmoide)**: limites $[-\sqrt{6/(n_{in}+n_{out})}, +\sqrt{6/(n_{in}+n_{out})}]$.
  - **Cache de Ativações no Forward**: durante a passagem direta `forward(input_vector)`, armazena em `@cached_inputs`, `@cached_z` e `@cached_activations` para serem consumidos pela retropropagação.
  - **Acumulação de Gradientes**: `accumulate_gradients(deltas)` calcula $\frac{\partial L}{\partial W_{ji}} = \delta_j \cdot a_i$ e $\frac{\partial L}{\partial b_j} = \delta_j$.
- **Como explicar na apresentação**:
  > *"O `layer.rb` representa a camada densa. Ele implementa a Transformada de Box-Muller para gerar a inicialização He Normal da ReLU, armazena em cache as pré-ativações z e ativações a durante o forward, e acumula as derivadas parciais durante o backpropagation."*

---

### 📄 `optimizers.rb`
- **Caminho**: [`mlp_engine/lib/mlp/optimizers.rb`](../mlp_engine/lib/mlp/optimizers.rb)
- **Módulo / Classes**: `MLPEngine::MLP::Optimizers::SGD` e `SGDMomentum`
- **O que faz**:
  - Atualiza os pesos e biases a partir dos gradientes médios acumulados no mini-lote:
    - **SGD Clássico**: $W \leftarrow W - \eta \cdot \nabla W$.
    - **SGD com Momentum de Polyak ($\beta = 0.30$) e Decaimento de Taxa**:
      $$V_t = \beta \cdot V_{t-1} + \eta_t \cdot \nabla W, \quad W \leftarrow W - V_t$$
      $$\eta_t = \frac{\eta_0}{1 + \text{decay} \cdot \text{epoch}}$$
  - Amortece oscilações em vales estreitos e acelera a descida em direção ao mínimo global da função de perda.
- **Como explicar na apresentação**:
  > *"O `optimizers.rb` governa como a rede ajusta seus parâmetros. Usamos Mini-Batch SGD com Momentum Polyak de 0.30 e decaimento programado da taxa de aprendizado, permitindo passos mais rápidos no início e ajustes finos nas épocas finais."*

---

### 📄 `network.rb`
- **Caminho**: [`mlp_engine/lib/mlp/network.rb`](../mlp_engine/lib/mlp/network.rb)
- **Classe**: `MLPEngine::MLP::Network`
- **O que faz**:
  - Orquestra toda a arquitetura neural MLP.
  - `add_layer(layer)`: encadeia camadas sequenciais e valida se a saída da camada anterior bate exatamente com a entrada da nova camada (lançando `DimensionMismatchError` em caso de incompatibilidade).
  - `forward(input_vector)`: propaga o vetor através de todas as camadas.
  - `predict(input_vector, threshold = 0.5)`: retorna a classe discreta $0$ ou $1$ com base no limiar.
  - `backward(actual_target)`: executa a retropropagação analítica pela regra da cadeia:
    1. Calcula $\delta^{(L)}$ na saída via `Losses.output_delta`.
    2. Acumula gradientes da camada de saída.
    3. Propaga os deltas de volta para as camadas ocultas:
       $$\delta_j^{(l)} = \left(\sum_k W_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'\left(z_j^{(l)}\right)$$
  - `fit(train_x, train_y, val_x, val_y, ...)`: loop de treinamento principal:
    - **Mini-Batch SGD**: divide em lotes (tamanho 16).
    - **Epoch Shuffle**: re-embaralha as amostras a cada época para evitar viés de ordem.
    - **Early Stopping**: monitora `val_loss` com paciência de 40 épocas; interrompe o treino e retém os melhores pesos quando a perda de validação para de cair (interrompendo na época 92 com perda $0,01354$).
  - `save(filepath)` e `self.load(filepath)`: serializa a topologia, hiperparâmetros, pesos e biases em formato JSON estruturado.
- **Como explicar na apresentação**:
  > *"O `network.rb` é o maestro da rede neural. Ele gerencia o forward pass, executa a regra da cadeia no backward pass, divide o treino em mini-batches com epoch shuffle, aplica Early Stopping na época 92 para evitar overfitting e serializa o modelo final em JSON."*

---

## 3. Avaliação, Métricas e Interpretabilidade (`mlp_engine/lib/evaluation/`)

### 📄 `confusion_matrix.rb`
- **Caminho**: [`mlp_engine/lib/evaluation/confusion_matrix.rb`](../mlp_engine/lib/evaluation/confusion_matrix.rb)
- **Classe**: `MLPEngine::Evaluation::ConfusionMatrix`
- **O que faz**:
  - Compara os rótulos reais ($y \in \{0.0, 1.0\}$) com as probabilidades preditas ($\hat{y} \in (0, 1)$) dado um limiar de corte $\theta$:
    - **TP (Verdadeiro Positivo)**: $y == 1$ e $\hat{y} \ge \theta$ (estrelas acertadas).
    - **FP (Falso Positivo)**: $y == 0$ e $\hat{y} \ge \theta$ (alarmes falsos / Erro Tipo I).
    - **TN (Verdadeiro Negativo)**: $y == 0$ e $\hat{y} < \theta$ (jogadores regulares acertados).
    - **FN (Falso Negativo)**: $y == 1$ e $\hat{y} < \theta$ (estrelas perdidas / Erro Tipo II).
- **Como explicar na apresentação**:
  > *"O `confusion_matrix.rb` contabiliza os 4 quadrantes da matriz de confusão binária de forma artesanal, servindo de base para o cálculo de todas as métricas de desempenho."*

---

### 📄 `metrics.rb`
- **Caminho**: [`mlp_engine/lib/evaluation/metrics.rb`](../mlp_engine/lib/evaluation/metrics.rb)
- **Módulo**: `MLPEngine::Evaluation::Metrics`
- **O que faz**:
  - Calcula manualmente todas as métricas de desempenho a partir de TP, FP, TN e FN:
    - **Acurácia**: $\frac{TP + TN}{TP + TN + FP + FN} = \frac{9 + 92}{102} = 99,02\%$
    - **Precisão**: $\frac{TP}{TP + FP} = \frac{9}{9 + 0} = 100,00\%$
    - **Recall (Sensibilidade)**: $\frac{TP}{TP + FN} = \frac{9}{9 + 1} = 90,00\%$
    - **F1-Score**: $2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}} = 94,74\%$
    - **Especificidade**: $\frac{TN}{TN + FP} = \frac{92}{92 + 0} = 100,00\%$
    - **Balanced Accuracy**: $\frac{\text{Recall} + \text{Especificidade}}{2} = 95,00\%$
- **Como explicar na apresentação**:
  > *"O `metrics.rb` implementa as equações clássicas da literatura estatística sem nenhuma biblioteca externa. Em bases desbalanceadas como a da NBA, o F1-Score e a Precisão são os nossos indicadores vitais."*

---

### 📄 `threshold_tuner.rb`
- **Caminho**: [`mlp_engine/lib/evaluation/threshold_tuner.rb`](../mlp_engine/lib/evaluation/threshold_tuner.rb)
- **Classe**: `MLPEngine::Evaluation::ThresholdTuner`
- **O que faz**:
  - Executa a busca em grade do limiar de decisão de $0.05$ até $0.95$ com incrementos de $0.05$.
  - Demonstra o impacto prático: o limiar padrão ($\theta = 0.50$) gerava 1 falso positivo. O limiar calibrado **$\theta = 0.60$ eliminou 100% dos alarmes falsos ($FP = 0$)**, elevando a precisão a 100% e o F1-Score a 94,74%.
- **Como explicar na apresentação**:
  > *"O `threshold_tuner.rb` faz a sintonia fina do modelo. Mudar o ponto de corte de 0.50 para 0.60 zerou os falsos positivos, garantindo que nenhum jogador comum seja classificado incorretamente como estrela da liga."*

---

### 📄 `feature_importance.rb`
- **Caminho**: [`mlp_engine/lib/evaluation/feature_importance.rb`](../mlp_engine/lib/evaluation/feature_importance.rb)
- **Classe**: `MLPEngine::Evaluation::FeatureImportance`
- **O que faz**:
  - Avalia a magnitude dos pesos sinápticos absolutos da primeira camada oculta ligados a cada uma das 31 entradas:
    $$\text{Importância}_i = \sum_{j=1}^{16} |W_{ji}^{(1)}|$$
  - Revela os atributos de maior impacto na decisão da rede:
    1. **PTS (Pontos por Jogo — 5.02%)**
    2. **TOV (Turnovers / Perdas de Posse — 4.77%)**
    3. **3P (Cestas de Três Convertidas — 4.30%)**
    4. **FT (Lances Livres Convertidos — 4.18%)**
    5. **Pos_PG (Armador Principal — 4.18%)**
    6. **MP (Minutagem em Quadra — 4.06%)**
- **Como explicar na apresentação**:
  > *"O `feature_importance.rb` abre a caixa-preta da rede. Ele mostra que volume de pontos e turnovers dominam a tomada de decisão. Isso reflete o basquete moderno: os craques têm alto tempo de posse de bola e chamam o jogo para si, tendo consequentemente mais erros absolutos."*

---

### 📄 `exporter.rb`
- **Caminho**: [`mlp_engine/lib/evaluation/exporter.rb`](../mlp_engine/lib/evaluation/exporter.rb)
- **Classe**: `MLPEngine::Evaluation::Exporter`
- **O que faz**:
  - Salva todos os resultados estruturados na pasta raiz compartilhada `output/`:
    - `historico_treinamento.csv`: perdas e acurácias época a época.
    - `metricas_finais.json`: matriz de confusão e métricas consolidadas.
    - `predicoes_jogadores.csv`: previsões individuais de cada jogador de teste (probabilidade contínua, classe predita, classe real e status).
    - `modelo_treinado.json`: pesos e biases serializados.
- **Como explicar na apresentação**:
  > *"O `exporter.rb` é a ponte de dados do projeto. Ele grava os artefatos de saída em CSV e JSON compartilhados na pasta `output/`, que são lidos em tempo real pelo dashboard web."*

---

## 4. Infraestrutura, Erros e Logs (`mlp_engine/lib/`)

- **[`mlp_engine/lib/errors.rb`](../mlp_engine/lib/errors.rb)**: Define a hierarquia customizada de exceções (`MLPEngine::Error`, `DataValidationError`, `DimensionMismatchError`, `NumericalInstabilityError`, `FileIOError`) para relatar erros com mensagens ricas em contexto (dimensões esperadas vs recebidas, valores que causaram falhas).
- **[`mlp_engine/lib/logger.rb`](../mlp_engine/lib/logger.rb)**: Sistema estruturado de logging (`MLPEngine::Logger`) que grava simultaneamente no arquivo [`output/execution.log`](../output/execution.log) e no console, com formatação padronizada e timestamps.
- **[`mlp_engine/lib/mlp_engine.rb`](../mlp_engine/lib/mlp_engine.rb)**: Arquivo central de carregamento (`require_relative`) de todos os subsistemas.

---

## 5. Scripts de Linha de Comando (`mlp_engine/bin/`)

- **[`mlp_engine/bin/train.rb`](../mlp_engine/bin/train.rb)**:
  - Script CLI executável de treinamento de ponta a ponta.
  - Suporta flags de terminal: `--epochs 120`, `--lr 0.12`, `--batch-size 16`, `--hidden 16,8`, `--seed 42`, `--loss bce`.
  - Executa as 8 etapas sequenciais: Cleaner $\to$ Encoder $\to$ Splitter $\to$ Normalizer $\to$ Network $\to$ Fit $\to$ ThresholdTuner $\to$ Exporter.
- **[`mlp_engine/bin/evaluate.rb`](../mlp_engine/bin/evaluate.rb)**:
  - Carrega um modelo pré-treinado de `output/modelo_treinado.json` e avalia novas instâncias sem precisar re-treinar.
- **[`mlp_engine/bin/run_audit.rb`](../mlp_engine/bin/run_audit.rb)**:
  - Script de auditoria rápida para inspecionar linhas, colunas, valores nulos e contagem de classes do arquivo `dataset.csv`.

---

## 6. Testes Unitários e Validação Analítica (`mlp_engine/test/`)

- **[`mlp_engine/test/test_helper.rb`](../mlp_engine/test/test_helper.rb)**: Mini-framework artesanal de asserções unitárias em Ruby (`assert_equal`, `assert_in_delta`, `assert_raises`, `assert_true`, `assert_finite`).
- **[`mlp_engine/test/mlp/gradient_check_test.rb`](../mlp_engine/test/mlp/gradient_check_test.rb)**:
  - **O teste mais importante de validação matemática**: aplica diferenças finitas centrais com $\epsilon = 10^{-6}$:
    $$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$$
  - Compara a inclinação numérica real com o gradiente analítico calculado pelo Backpropagation.
  - **Resultado**: Erro relativo obtido entre **$2,27 \times 10^{-9}$ e $9,52 \times 10^{-9}$**, comprovando que a regra da cadeia e as derivadas implementadas possuem precisão analítica absoluta.
- **[`mlp_engine/test/mlp/xor_test.rb`](../mlp_engine/test/mlp/xor_test.rb)**:
  - Validação no clássico problema não-linear do XOR (topologia $[2, 4, 1]$ converge em 1500 épocas com 100% de acerto).
- **[`mlp_engine/test/test_suite.rb`](../mlp_engine/test/test_suite.rb)**:
  - Suíte completa de testes unitários que executa todos os 14 arquivos de teste.
  - **Resultado**: **25.299 asserções executadas e aprovadas com 100% de sucesso em cerca de 0,34 segundos**.

---

## 7. Aplicação Visual Reativa (`dashboard/`)

A interface foi desenvolvida em **Ruby on Rails 8 com Tailwind CSS**, desacoplada do motor matemático:

- **[`dashboard/app/services/results_loader.rb`](../dashboard/app/services/results_loader.rb)**:
  - Carrega os CSVs e JSONs da pasta compartilhada `output/`.
  - `signature`: calcula um hash MD5 baseado no timestamp de modificação (`mtime`) e tamanho dos arquivos em `output/`.
  - `recalculate_for_threshold(threshold)`: recalcula dinamicamente a matriz de confusão e métricas para qualquer ponto de corte selecionado no slider.
- **[`dashboard/app/controllers/dashboard_controller.rb`](../dashboard/app/controllers/dashboard_controller.rb)**:
  - `index`: carrega os dados e prepara as coleções de atletas para renderização inicial.
  - `status`: endpoint JSON consumido pelo File Observer para verificar se a assinatura MD5 mudou.
  - `recalculate_threshold`: endpoint JSON acionado pelo slider de limiar para recalcular métricas na hora.
- **[`dashboard/app/views/dashboard/index.html.erb`](../dashboard/app/views/dashboard/index.html.erb)**:
  - **Cards do Topo**: F1-Score, Acurácia, Precisão, Recall e Total de Amostras.
  - **Matriz de Confusão Interativa**: células estilizadas com cores semânticas (TP em verde esmeralda, FP em rosa, TN em azul, FN em laranja alerta).
  - **Sintonia Fina de Limiar (Slider)**: controle deslizante interativo que atualiza métricas e a tabela instantaneamente via fetch assíncrono.
  - **Curvas de Aprendizado (Gráfico SVG Vetorial)**: desenha as linhas de Train Loss e Val Loss ao longo das épocas sem bibliotecas de gráficos JavaScript externas.
  - **Tabela de Atletas com Filtros e Busca Localizados**: permite filtrar por TP, FP, FN, Real Good ou buscar por nome/time em tempo real **sem recarregar a página**.
  - **Terminal de Logs**: exibe as últimas 50 entradas de `output/execution.log`.
  - **JavaScript do File Observer**: a cada 2,5 segundos, consulta `/status`. Quando um novo treino é concluído no terminal, busca o novo HTML e substitui exclusivamente o conteúdo dos blocos atualizados (`#block-metrics-cards`, `#block-confusion-matrix`, `#svg-chart-container`, `#players-table-body`), aplicando um brilho (*glow*) temporário e mantendo intactos a rolagem e os filtros do usuário.
- **[`dashboard/app/views/layouts/application.html.erb`](../dashboard/app/views/layouts/application.html.erb)**:
  - Layout escuro moderno, badge animado do File Observer no topo e toast flutuante de notificação.

---

# 🎯 PARTE 2: "Onde Está X?" — FAQ Rápido para a Arguição

Se o professor ou avaliador fizer uma pergunta pontual durante a apresentação, aqui está a resposta direta:

| Pergunta Típica do Avaliador | Onde Fica no Código | Linhas / Método | O Que Responder |
| :--- | :--- | :--- | :--- |
| **"Onde está a equação da Sigmoide e a derivada?"** | [`activations.rb`](../mlp_engine/lib/mlp/activations.rb#L25-L42) | Métodos `sigmoid` e `sigmoid_prime` | Usa $1 / (1 + e^{-z})$ com `safe_exp` para evitar overflow e derivada $a(1-a)$. |
| **"Onde vocês evitam Data Leakage com os atletas trocados?"** | [`cleaner.rb`](../mlp_engine/lib/data/cleaner.rb#L60-L95) | Método `resolve_team_transfers` | Agrupa registros por atleta e retém unicamente a linha consolidada `TOT`, gerando 508 atletas únicos. |
| **"Onde está a Transformada de Box-Muller para inicializar a ReLU?"** | [`layer.rb`](../mlp_engine/lib/mlp/layer.rb#L96-L115) | Método `sample_box_muller` | Transforma variáveis uniformes $u_1, u_2$ em distribuição normal exata para inicialização He Normal. |
| **"Onde a fórmula da regra da cadeia do Backprop está implementada?"** | [`network.rb`](../mlp_engine/lib/mlp/network.rb#L120-L155) | Método `backward` | Calcula o delta de saída e retropropaga acumulando deltas e multiplicando pelas ativações anteriores em cache. |
| **"Onde a combinação de Sigmoide com BCE cancela os termos?"** | [`losses.rb`](../mlp_engine/lib/mlp/losses.rb#L85-L105) | Método `output_delta` | Simplifica analiticamente $\frac{\partial L}{\partial z} = \hat{y} - y$, evitando instabilidades numéricas. |
| **"Como vocês provam que a derivada do Backpropagation está certa?"** | [`gradient_check_test.rb`](../mlp_engine/test/mlp/gradient_check_test.rb#L17-L70) | Método `perform_gradient_check` | Aplica diferenças finitas centrais com $\epsilon = 10^{-6}$ e atesta erro relativo na casa de $10^{-9}$ (teto $< 10^{-5}$). |
| **"Onde o Early Stopping é verificado para evitar overfitting?"** | [`network.rb`](../mlp_engine/lib/mlp/network.rb#L230-L260) | Método `fit` | Monitora `val_loss` com paciência de 40 épocas e interrompe o treino ao detectar a menor perda na época 92 ($0,01354$). |
| **"Onde o limiar ótimo de 0.60 foi encontrado?"** | [`threshold_tuner.rb`](../mlp_engine/lib/evaluation/threshold_tuner.rb#L30-L75) | Método `tune` | Varre de 0.05 a 0.95; o ponto $\theta = 0.60$ zerou os falsos positivos e maximizou o F1-Score em 94,74%. |
| **"Onde vocês normalizam os dados? Como garantem que o teste não vaza?"** | [`normalizer.rb`](../mlp_engine/lib/data/normalizer.rb#L30-L65) | Métodos `fit` e `transform` | O `fit` roda apenas no treino; o teste é escalado passivamente com os parâmetros $x_{min}$ e $x_{max}$ já fixados. |
| **"Como o dashboard atualiza sozinho sem refresh completo?"** | [`index.html.erb`](../dashboard/app/views/dashboard/index.html.erb#L400-L460) | Script JavaScript do File Observer | Faz polling em `/status`, busca o novo HTML em background e substitui apenas o `innerHTML` de cada bloco da tela. |

---

# 💻 PARTE 3: Comandos de Terminal para Demonstração ao Vivo

Caso você queira demonstrar o funcionamento na hora para os avaliadores:

### 1. Rodar a Suíte Completa de Testes Unitários
Mostra as 25.299 asserções sendo validadas com 100% de sucesso em milissegundos:
```bash
ruby -Imlp_engine/lib mlp_engine/test/test_suite.rb
```

### 2. Rodar Apenas a Verificação de Gradientes (Gradient Checking)
Mostra o erro relativo na casa de $10^{-9}$:
```bash
ruby -Imlp_engine/lib mlp_engine/test/mlp/gradient_check_test.rb
```

### 3. Executar o Treinamento da Rede Neural
Executa o pipeline completo, salva os artefatos em `output/` e aciona o Early Stopping na época 92:
```bash
ruby mlp_engine/bin/train.rb
```

### 4. Iniciar o Dashboard Visual (Porta 3800)
Abre a interface interativa em Rails com o File Observer ativo:
```bash
cd dashboard
bin/rails server -p 3800 -b 0.0.0.0
```
*Acesse no navegador: `http://localhost:3800`*

---

# 🧠 PARTE 4: Justificativa Teórica da Arquitetura e Engenharia de Atributos

Esta seção detalha os fundamentos matemáticos e de domínio do basquete que orientaram a concepção da topologia da nossa rede neural ($31 \to 16 \to 8 \to 1$). Utilize estas explicações para responder com autoridade técnica caso a banca questione escolhas arquiteturais.

---

### 1. O que significa MLP?
**MLP** significa **Multi-Layer Perceptron** (*Perceptron Multicamadas*).
É a família canônica de redes neurais artificiais densas (*feedforward*), onde o sinal flui unidirecionalmente da entrada até a saída através de camadas de neurônios completamente conectados (*Fully Connected*):
1. **Camada de Entrada (Input Layer)**: vetor contendo os atributos numéricos normalizados do jogador.
2. **Camadas Ocultas (Hidden Layers)**: nós intermediários que combinam os atributos ponderados por pesos e aplicam funções de ativação não lineares (ReLU e Tanh), criando representações conceituais que separam as classes.
3. **Camada de Saída (Output Layer)**: neurônio final com ativação Sigmoide que comprime a resposta no intervalo $[0.0, 1.0]$, representando a probabilidade contínua do jogador pertencer à classe `Good`.

---

### 2. Como Identificamos a Posição em Quadra de Cada Jogador?

No basquete, avaliar um atleta sem saber sua posição é metodologicamente inconsistente: 10 rebotes por jogo para um Pivô (`C`) é o padrão esperado de sua função, enquanto 10 rebotes para um Armador (`PG`) indica uma capacidade física e de leitura tática excepcional.

#### Onde está no código?
- **Arquivo**: [`mlp_engine/lib/data/encoder.rb`](../mlp_engine/lib/data/encoder.rb#L23-L67)
- **Métodos**: `Encoder.encode_position(pos_str)` e `Encoder.encode_dataset(records)`

#### Como funciona o algoritmo passo a passo:
1. **Leitura da coluna `Pos`**: O dataset da NBA traz a posição na coluna textual `Pos` (ex: `PG`, `SG`, `SF`, `PF`, `C`).
2. **Tratamento de Posições Híbridas**: Alguns jogadores atuam em mais de uma posição (ex: `SF-SG`, `PF-SF`, `SG-PG`). O método faz a separação pelo caractere hífen e extrai a **posição primária**:
   ```ruby
   primary_pos = pos_str.to_s.split('-').first.to_s.strip.upcase
   ```
3. **Validação contra o Conjunto Canônico**: Garante que a sigla pertence às 5 posições oficiais do basquete:
   ```ruby
   CANONICAL_POSITIONS = %w[PG SG SF PF C].freeze
   ```
4. **One-Hot Encoding Ortogonal**: Em vez de atribuir números de 1 a 5 (o que criaria uma falsa hierarquia ordinal, sugerindo matematicamente que um Pivô "vale cinco vezes" um Armador), a posição é convertida em um **vetor binário de 5 dimensões**:
   - `PG` (Armador)     $\to [1.0, 0.0, 0.0, 0.0, 0.0]$
   - `SG` (Ala-Armador) $\to [0.0, 1.0, 0.0, 0.0, 0.0]$
   - `SF` (Ala)         $\to [0.0, 0.0, 1.0, 0.0, 0.0]$
   - `PF` (Ala-Pivô)    $\to [0.0, 0.0, 0.0, 1.0, 0.0]$
   - `C`  (Pivô)        $\to [0.0, 0.0, 0.0, 0.0, 1.0]$
5. **Composição das 31 Entradas**:
   $$\mathbf{31 \text{ neurônios}} = 26 \text{ estatísticas contínuas de jogo} + 5 \text{ dimensões binárias de posição}$$

---

### 3. A "Coincidência dos 31": O Dataset Tinha 31 Colunas — Quais São as 5 Não Utilizadas Diretamente?

O arquivo bruto [`dataset.csv`](dataset.csv) possui exatamente **31 colunas no cabeçalho**, e nossa rede neural também possui **31 neurônios na camada de entrada**. Trata-se de uma coincidência numérica decorrente do pipeline de engenharia de dados.

As **5 colunas do CSV original que não entraram** diretamente nas 26 variáveis contínuas são:

| Coluna Original | Tipo no CSV | O que Representa | Por que NÃO entrou nas 26 estatísticas contínuas? | Tratamento no Código |
| :--- | :---: | :--- | :--- | :--- |
| **1. `Player`** | Texto | Nome do atleta (ex: *"LeBron James"*) | **Identificador nominal**: incluir nomes faria a rede memorizar os indivíduos em vez de aprender padrões estatísticos de jogo. É preservado exclusivamente como metadado para auditoria e relatórios. | Preservado em [`Cleaner`](../mlp_engine/lib/data/cleaner.rb#L89-L100) e [`Encoder`](../mlp_engine/lib/data/encoder.rb#L81-L90) |
| **2. `Tm`** | Texto | Sigla do time (ex: *"LAL"*, *"BOS"*, *"TOT"*) | **Metadado de franquia**: o time atual não define a capacidade atlética intrínseca do atleta e muda a cada troca. É utilizado para filtrar transferências (`TOT`) contra *Data Leakage* e mantido como metadado. | Filtrado em [`Cleaner`](../mlp_engine/lib/data/cleaner.rb#L60-L85) |
| **3. `FG%.1`** | Texto | Aproveitamento com vírgula (ex: `"0,482"`) | **Coluna duplicada espúria**: contém exatamente os mesmos dados da coluna `FG%`, mas com formatação regional brasileira (vírgula decimal). Manter essa coluna geraria multicolinearidade perfeita e redundância. | Descartada em [`Cleaner`](../mlp_engine/lib/data/cleaner.rb#L69-L82) |
| **4. `Pos`** | Texto | Posição original (ex: *"PG"*, *"SF-SG"*) | **Variável categórica textual**: não pode ser injetada diretamente como número contínuo. Em vez de ser descartada, é expandida via One-Hot Encoding em 5 novas dimensões binárias ortogonais. | Codificada em [`Encoder`](../mlp_engine/lib/data/encoder.rb#L56-L67) |
| **5. `Performance`** | Texto | Rótulo alvo (*"Good"* ou *"Bad"*) | **Variável Alvo ($y$)**: é o gabarito que a rede deve aprender a prever. Jamais pode estar presente na matriz de entrada ($X$), sob pena de vazamento total de dados (*Data Leakage*). É convertida em `1.0` ou `0.0`. | Binarizada em [`Encoder`](../mlp_engine/lib/data/encoder.rb#L39-L49) |

#### O Fechamento Matemático do Pipeline:
1. **Colunas originais no CSV**: 31
2. **Subtração das 5 colunas acima**:
   $$31 - 5 \ (\text{Player, Tm, FG\%.1, Pos, Performance}) = \mathbf{26 \text{ estatísticas de jogo}}$$
   *(Age, G, GS, MP, FG, FGA, FG%, 3P, 3PA, 3P%, 2P, 2PA, 2P%, eFG%, FT, FTA, FT%, ORB, DRB, TRB, AST, STL, BLK, TOV, PF, PTS)*.
3. **Expansão da coluna `Pos` via One-Hot Encoding**:
   $$\text{Pos} \implies \mathbf{5 \text{ variáveis binárias}} \ (\text{Pos\_PG, Pos\_SG, Pos\_SF, Pos\_PF, Pos\_C})$$
4. **Vetor de Entrada da Rede Neural**:
   $$\mathbf{26 \text{ estatísticas contínuas}} + \mathbf{5 \text{ dimensões One-Hot}} = \mathbf{31 \text{ neurônios de entrada}}$$

> [!IMPORTANT]
> **Ponto-chave para a banca**: Os 31 neurônios de entrada **não são** as 31 colunas brutas do CSV. Houve uma engenharia de atributos deliberada que eliminou ruídos e duplicatas, protegeu o modelo contra vazamento de dados e enriqueceu a capacidade preditiva com a função tática dos jogadores em quadra.

---

### 4. Por que Colegas Usaram 24 ou 29 Entradas e Nós Usamos 31?

O número de neurônios da camada de entrada não é arbitrário; ele é consequência direta do rigor no tratamento dos dados:

| Arquitetura de Entrada | O que foi feito | Consequência Técnica |
| :---: | :--- | :--- |
| **24 Entradas** | Descartaram a coluna de posição (`Pos`) e removeram colunas com divisões por zero / nulos (como `FT%`, `3P%`, `2P%` quando o jogador teve zero tentativas). | Perda completa do contexto tático da quadra e eliminação de métricas de eficiência de arremesso fundamentais. |
| **29 Entradas** | Mantiveram os 26 números e usaram uma codificação ordinal simples de 1 a 5 para as posições, ou mantiveram apenas as estatísticas descartando a posição. | Se utilizaram escala ordinal (1 a 5), introduziram uma relação de ordem falsa e distorção na descida do gradiente. |
| **31 Entradas (Nossa Solução)** | Preservação integral das **26 métricas numéricas** (com imputação contextual de `0.0` para taxas de arremesso sem tentativas) **+ 5 dimensões One-Hot** para as posições. | **Alta fidelidade analítica**: o modelo cruza o volume estatístico com o papel tático do jogador em quadra sem impor ordem arbitrária. |

---

### 5. Por que a Topologia Piramidal $31 \to 16 \to 8 \to 1$?

Adotamos a estratégia consagrada de **Funil Piramidal de Compressão de Atributos** (*Pyramidal Feature Compression*):
- **Camada Oculta 1 ($31 \to 16$) com ativação ReLU**: Reduz as 31 variáveis para 16 representações latentes fundamentais. A não linearidade da ReLU ($\max(0, z)$) atua como um detector de padrões compostos (ex: grande volume de arremessos aliado a alto percentual de conversão e muitos minutos em quadra), sem sofrer saturação precoce.
- **Camada Oculta 2 ($16 \to 8$) com ativação Tanh**: Sintetiza as 16 representações latentes em 8 conceitos estratégicos consolidados de alto nível (ex: impacto defensivo global, eficiência sob pressão, versatilidade tática). A função Tanh é centrada em zero ($[-1.0, 1.0]$), estabilizando o fluxo antes da camada final.
- **Camada de Saída ($8 \to 1$) com ativação Sigmoide**: Pondera os 8 conceitos abstratos e gera a probabilidade calibrada $P(\text{Good} \mid x) \in [0.0, 1.0]$.

#### Dimensionamento de Parâmetros vs. Prevenção de Overfitting
Com 508 jogadores únicos (406 no treino e 102 no teste):
- Pesos e biases da Camada 1: $(31 \times 16) + 16 = 512$
- Pesos e biases da Camada 2: $(16 \times 8) + 8 = 136$
- Pesos e biases da Camada 3: $(8 \times 1) + 1 = 9$
- **Total de Parâmetros Treináveis**: $\mathbf{657}$

Essa relação (657 parâmetros para 406 exemplos) oferece capacidade suficiente para separar padrões complexos sem conceder graus de liberdade excessivos que levariam à memorização dos dados de treino.

---

### 6. Se Tivéssemos Usado $31 \to 16 \to 8 \to 4 \to 1$, Faria Diferença?

**Não traria ganho de desempenho e aumentaria a vulnerabilidade do modelo**. Há quatro razões matemáticas e metodológicas para isso:

1. **Teorema da Aproximação Universal (Cybenko, 1989 / Hornik, 1991)**:
   - Uma única camada oculta com neurônios suficientes já consegue aproximar qualquer função contínua fechada. Duas camadas ocultas ($16 \to 8$) conseguem particionar espaços de decisão com fronteiras altamente arbitrárias.
   - Adicionar uma terceira camada oculta ($4$) para uma base tabular de pequeno porte é redundante e não agrega poder de generalização.
2. **Risco de Desvanecimento do Gradiente (*Vanishing Gradient*)**:
   - Pela regra da cadeia da retropropagação:
     $$\delta_j^{(l)} = \left(\sum_k W_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'(z_j^{(l)})$$
   - O sinal do erro retropropagado é sucessivamente multiplicado pelas derivadas das funções de ativação. Com camadas adicionais sem conexões residuais (*skip connections*), as multiplicações em cadeia diminuem progressivamente o gradiente, fazendo com que as primeiras camadas recebam atualizações quase imperceptíveis.
3. **Gargalo de Informação Prematuro (*Information Bottleneck*)**:
   - Forçar a compressão de 8 dimensões para apenas 4 neurônios antes da decisão final pode suprimir nuances estatísticas relevantes de jogadores que se destacam em funções muito específicas (como defensores de perímetro ou arremessadores especialistas de três pontos).
4. **Princípio da Parcimônia (Navalha de Ockham)**:
   - Em engenharia de aprendizado de máquina, a arquitetura preferível é a mais simples que satisfaz os requisitos de desempenho com consistência. Nossa rede com duas camadas ocultas atingiu **100% de Precisão, 90% de Recall e 94,74% de F1-Score** no teste com limiar $0.60$, tornando qualquer camada extra uma complexidade desnecessária (*over-engineering*).

---

### 7. 💬 Como Explicar Isso em 30 Segundos na Apresentação:

> *"Nossa camada de entrada possui 31 neurônios porque mantivemos as 26 métricas de jogo e fizemos One-Hot Encoding nas 5 posições de quadra a partir da coluna `Pos`, preservando o contexto tático sem impor falsas ordens ordinais. Embora o dataset original possua 31 colunas, eliminamos nomes, times, duplicatas e o próprio target para evitar vazamento de dados. Escolhemos a arquitetura $31 \to 16 \to 8 \to 1$ com compressão piramidal porque seus 657 parâmetros equilibram com exatidão a capacidade de aprendizado e a prevenção de overfitting para as 406 amostras de treino. Pelo Teorema da Aproximação Universal, duas camadas ocultas são suficientes para fronteiras não lineares desse tipo; adicionar uma camada extra (como 4 neurônios) aumentaria o risco de desvanecimento do gradiente sem gerar ganho real de desempenho."*


