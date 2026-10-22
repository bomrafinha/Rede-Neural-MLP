# 📋 Checklist Granular de Tarefas — Rede Neural MLP & Dashboard

Este documento é a **fonte da verdade operacional** para o desenvolvimento do projeto. Cada item representa uma micro-tarefa atômica e individual.

> [!IMPORTANT]
> **Instrução para Agentes e Desenvolvedores:**
> - A cada micro-tarefa concluída, marque o item correspondente como realizado substituindo `- [ ]` por `- [x]`.
> - **NUNCA delete ou remova itens deste arquivo**. O histórico completo deve ser preservado.
> - Não agrupe tarefas: execute e valide cada passo antes de avançar para o próximo.

---

## 🗂️ Fase 0: Estrutura Base e Ambiente do Motor (`mlp_engine/`)

- [x] 0.1. Criar a estrutura física de subpastas em `mlp_engine/`: `lib/data/`, `lib/mlp/`, `lib/evaluation/`, `bin/` e `test/`.
- [x] 0.2. Criar a pasta compartilhada `output/` na raiz do projeto com arquivo `.gitkeep`.
- [x] 0.3. Criar o arquivo central da biblioteca `mlp_engine/lib/mlp_engine.rb` para gerenciar os `require_relative` de todos os módulos.
- [x] 0.4. Configurar arquivo base de execução de testes `mlp_engine/test/test_helper.rb` com asserções primitivas e semente pseudo-aleatória fixa (`Random.new(42)`).
- [x] 0.5. Validar que o Ruby 4.0.2 carrega a estrutura base sem erros de sintaxe ou de caminho (`ruby -Imlp_engine/lib mlp_engine/lib/mlp_engine.rb`).
- [x] 0.6. Criar hierarquia de exceções customizadas em `mlp_engine/lib/errors.rb` (`MLPEngine::Error`, `DataValidationError`, `DimensionMismatchError`, `NumericalInstabilityError`, `FileIOError`).
- [x] 0.7. Implementar classe de log estruturado `mlp_engine/lib/logger.rb` com saída simultânea no console e em `output/execution.log` utilizando `Logger` do Ruby stdlib para registrar todo o ciclo operacional (carregamento, marcos do pipeline, épocas de treino e métricas em `INFO`) e falhas/exceções (`WARN`, `ERROR`, `FATAL`).
- [x] 0.8. Adicionar testes unitários para a hierarquia de erros e o logger em `mlp_engine/test/errors_and_logger_test.rb`.

---

## 🧹 Fase 1: Pipeline e Higienização de Dados da NBA (`mlp_engine/lib/data/`)

### 1.1 Ingestão e Leitura Segura
- [x] 1.1.1. Implementar `CsvReader` ou método em `mlp_engine/lib/data/cleaner.rb` utilizando `CSV.read` com encoding UTF-8 forçado.
- [x] 1.1.2. Tratar exceções de arquivo não encontrado ou caminho relativo inválido para `documentation/dataset.csv`.
- [x] 1.1.3. Sanitizar nomes de cabeçalhos removendo espaços em branco acidentais nas extremidades.

### 1.2 Sanitização de Colunas e Linhas Corrompidas
- [x] 1.2.1. Implementar detecção e descarte da coluna duplicada `FG%.1` (formato brasileiro com vírgula).
- [x] 1.2.2. Implementar detecção e remoção da linha 218 (registro inteiramente nulo).
- [x] 1.2.3. Implementar tratamento para a linha 462 (Kristaps Porziņģis com `Performance` ausente), descartando do conjunto rotulado de treino/teste e preservando para inferência qualitativa.
- [x] 1.2.4. Validar que a base resultante possui exatamente 622 instâncias rotuladas (570 `Bad` e 52 `Good`).

### 1.3 Resolução de Transferências (`Tm == 'TOT'`) contra Data Leakage
- [x] 1.3.1. Identificar todos os jogadores com registros múltiplos por temporada.
- [x] 1.3.2. Para atletas transferidos, reter unicamente a linha consolidada com `Tm == 'TOT'`.
- [x] 1.3.3. Descartar todas as linhas parciais por franquia desses atletas transferidos.
- [x] 1.3.4. Para atletas que jogaram em apenas uma equipe na temporada, manter sua linha original intacta.
- [x] 1.3.5. Validar que cada atleta possui exatamente uma única linha na base sanitizada final (~539 atletas).

### 1.4 Imputação Contextual de Valores Nulos
- [x] 1.4.1. Detectar valores nulos na coluna `FT%` quando `FTA == 0` e imputar o float `0.0`.
- [x] 1.4.2. Detectar valores nulos na coluna `3P%` quando `3PA == 0` e imputar o float `0.0`.
- [x] 1.4.3. Detectar valores nulos na coluna `2P%` quando `2PA == 0` e imputar o float `0.0`.
- [x] 1.4.4. Detectar valores nulos nas colunas `FG%` e `eFG%` quando `FGA == 0` e imputar o float `0.0`.
- [x] 1.4.5. Implementar asserção defensiva: garantir que nenhuma coluna estatística contenha `nil`, `NaN` ou string vazia.

### 1.5 Codificação de Atributos (Encoding)
- [x] 1.5.1. Criar a classe `Encoder` em `mlp_engine/lib/data/encoder.rb`.
- [x] 1.5.2. Mapear o alvo `Performance`: `Good` $\to 1.0$ e `Bad` $\to 0.0$.
- [x] 1.5.3. Implementar One-Hot Encoding manual para a coluna `Pos`, gerando 5 atributos binários (`Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`).
- [x] 1.5.4. Tratar posições híbridas (ex: `SF-PF`) atribuindo `1.0` à posição primária (`SF`).
- [x] 1.5.5. Isolar identificadores descritivos (`Player`, `Tm`) em metadados para auditoria, excluindo-os da matriz de features de entrada da rede.

### 1.6 Divisão Estratificada (Train/Test Split)
- [x] 1.6.1. Criar a classe `Splitter` em `mlp_engine/lib/data/splitter.rb`.
- [x] 1.6.2. Separar os índices dos exemplos positivos (`Good` = 1.0) e negativos (`Bad` = 0.0).
- [x] 1.6.3. Implementar embaralhamento determinístico com semente pseudo-aleatória configurável (`Random.new(seed)`).
- [x] 1.6.4. Separar 80% dos exemplos de `Good` e 80% dos de `Bad` para o conjunto de Treino.
- [x] 1.6.5. Separar os 20% restantes de cada classe para o conjunto de Teste.
- [x] 1.6.6. Validar que o conjunto de Treino e o de Teste possuem rigorosamente a mesma proporção de `Good` (~8,3% a 8,5%).
- [x] 1.6.7. Validar que a interseção entre o conjunto de treino e o de teste é rigorosamente vazia (zero vazamento de dados).

### 1.7 Normalização dos Dados (Min-Max Scaling)
- [x] 1.7.1. Criar a classe `Normalizer` em `mlp_engine/lib/data/normalizer.rb`.
- [x] 1.7.2. Implementar método `fit` que calcula os mínimos ($x_{min}$) e máximos ($x_{max}$) **estritamente sobre o conjunto de Treino**.
- [x] 1.7.3. Implementar método `transform` que escala cada feature para o intervalo $[0.0, 1.0]$.
- [x] 1.7.4. Tratar colunas constantes ($x_{max} == x_{min}$) forçando escala $0.0$ para evitar divisão por zero.
- [x] 1.7.5. Aplicar a transformação no conjunto de Teste utilizando exclusivamente os parâmetros obtidos no Treino.
- [x] 1.7.6. Adicionar método `inverse_transform` caso seja necessário inspecionar valores desnormalizados.

### 1.8 Testes Unitários da Fase de Dados
- [x] 1.8.1. Criar `mlp_engine/test/data/cleaner_test.rb` testando descarte de nulos, filtro `TOT` e coluna `FG%.1`.
- [x] 1.8.2. Criar `mlp_engine/test/data/encoder_test.rb` validando One-Hot de posições e codificação de targets.
- [x] 1.8.3. Criar `mlp_engine/test/data/splitter_test.rb` validando proporção de estratificação e ausência de vazamento.
- [x] 1.8.4. Criar `mlp_engine/test/data/normalizer_test.rb` verificando que features ficam limitadas a $[0.0, 1.0]$.

---

## 📐 Fase 2: Álgebra Linear Primitiva e Matemática Segura (`mlp_engine/lib/mlp/`)

### 2.1 Operações Vetoriais e Matriciais Artesanais
- [x] 2.1.1. Criar módulo `mlp_engine/lib/mlp/math_utils.rb` contendo operações vetorizadas em Ruby.
- [x] 2.1.2. Implementar produto escalar seguro: `dot_product(vec_a, vec_b)` com asserção de tamanhos iguais.
- [x] 2.1.3. Implementar multiplicação matriz-vetor: `matrix_vector_mult(matrix, vector)`.
- [x] 2.1.4. Implementar soma de vetores: `vector_add(vec_a, vec_b)`.
- [x] 2.1.5. Implementar subtração de vetores: `vector_sub(vec_a, vec_b)`.
- [x] 2.1.6. Implementar multiplicação elemento-a-elemento (Hadamard): `hadamard_product(vec_a, vec_b)`.
- [x] 2.1.7. Implementar multiplicação vetor por escalar: `scalar_mult(scalar, vector)`.

### 2.2 Estabilidade Numérica e Proteção contra Overflow
- [x] 2.2.1. Implementar função `clamp(val, min_val, max_val)` para limitar limites operacionais.
- [x] 2.2.2. Implementar `safe_exp(z)` com clamp em $[-500.0, 500.0]$ para prevenir `Math::DomainError` e `Infinity`.
- [x] 2.2.3. Implementar `safe_log(x, epsilon = 1e-15)` para prevenir $\ln(0)$ e valores `-Infinity`.
- [x] 2.2.4. Implementar asserção defensiva `assert_finite!(numbers)` que lança erro explicativo se detectar `NaN` ou `Infinity`.

---

## ⚡ Fase 3: Funções de Ativação e Derivadas (`mlp_engine/lib/mlp/activations.rb`)

- [x] 3.1. Criar a classe ou módulo `Activations` em `mlp_engine/lib/mlp/activations.rb`.
- [x] 3.2. Implementar função **Sigmoide**: $\sigma(z) = \frac{1}{1 + e^{-z}}$ utilizando `safe_exp`.
- [x] 3.3. Implementar derivada da **Sigmoide**: $\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$.
- [x] 3.4. Implementar função **ReLU**: $f(z) = \max(0.0, z)$.
- [x] 3.5. Implementar derivada da **ReLU**: $f'(z) = 1.0$ se $z > 0$, caso contrário $0.0$.
- [x] 3.6. Implementar função **Tanh**: $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$.
- [x] 3.7. Implementar derivada da **Tanh**: $\tanh'(z) = 1.0 - \tanh^2(z)$.
- [x] 3.8. Implementar testes unitários em `mlp_engine/test/mlp/activations_test.rb` comparando valores analíticos com valores de referência.

---

## 📉 Fase 4: Funções de Custo / Perda (`mlp_engine/lib/mlp/losses.rb`)

- [x] 4.1. Criar o módulo `Losses` em `mlp_engine/lib/mlp/losses.rb`.
- [x] 4.2. Implementar **Erro Quadrático Médio (MSE)**: $L = \frac{1}{2} (y - \hat{y})^2$.
- [x] 4.3. Implementar gradiente do **MSE**: $\frac{\partial L}{\partial \hat{y}} = (\hat{y} - y)$.
- [x] 4.4. Implementar **Binary Cross-Entropy (BCE)**: $L = -[y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon)]$ com $\epsilon = 10^{-15}$.
- [x] 4.5. Implementar gradiente do **BCE**: $\frac{\partial L}{\partial \hat{y}} = \frac{\hat{y} - y}{(\hat{y} + \epsilon)(1 - \hat{y} + \epsilon)}$.
- [x] 4.6. Tratar a simplificação direta da combinação Sigmoide + BCE na camada de saída ($\delta_{out} = \hat{y} - y$).
- [x] 4.7. Implementar testes unitários em `mlp_engine/test/mlp/losses_test.rb` com casos de acerto total, erro total e valores intermediários.

---

## 🧱 Fase 5: Estrutura da Camada e Inicialização de Pesos (`mlp_engine/lib/mlp/layer.rb`)

- [x] 5.1. Criar a classe `Layer` em `mlp_engine/lib/mlp/layer.rb`.
- [x] 5.2. Definir atributos da camada: `input_size`, `output_size`, `weights`, `biases`, `activation_name`, `cached_inputs`, `cached_z`, `cached_activations`.
- [x] 5.3. Implementar **Inicialização de Xavier/Glorot** para camadas com ativação Sigmoide/Tanh:
  $$w_{ij} \sim \text{Uniforme}\left(-\sqrt{\frac{6}{n_{in} + n_{out}}}, \sqrt{\frac{6}{n_{in} + n_{out}}}\right)$$
- [x] 5.4. Implementar **Inicialização de He** para camadas com ativação ReLU:
  $$w_{ij} \sim \text{Normal}\left(0, \sqrt{\frac{2}{n_{in}}}\right)$$
- [x] 5.5. Implementar inicialização de Biases com pequenos valores configuráveis (zeros ou $0.01$).
- [x] 5.6. Suportar passagem de gerador pseudo-aleatório com seed (`Random.new(seed)`) para total reprodutibilidade.
- [x] 5.7. Validar dimensões das matrizes de pesos: tamanho $n_{out} \times n_{in}$ e biases de tamanho $n_{out}$.

---

## 🔄 Fase 6: Propagação Direta (Feedforward) (`mlp_engine/lib/mlp/network.rb`)

- [x] 6.1. Criar a classe `Network` em `mlp_engine/lib/mlp/network.rb`.
- [x] 6.2. Implementar método `add_layer` para encadeamento sequencial de camadas.
- [x] 6.3. Implementar método `forward(input_vector)`:
  - [x] 6.3.1. Validar que a dimensão do vetor de entrada coincide com a entrada da primeira camada.
  - [x] 6.3.2. Calcular o produto linear $z = W \cdot a_{in} + b$.
  - [x] 6.3.3. Aplicar a função de ativação $a = f(z)$.
  - [x] 6.3.4. Cachear $a_{in}$, $z$ e $a$ na camada atual para o backpropagation.
  - [x] 6.3.5. Repassar $a$ como entrada da próxima camada até o neurônio de saída.
- [x] 6.4. Retornar a probabilidade escalar $\hat{y} \in (0, 1)$ produzida na saída.
- [x] 6.5. Implementar método `predict(input_vector, threshold = 0.5)` que retorna a classe binária `0` ou `1`.

---

## 🔁 Fase 7: Retropropagação (Backpropagation) e Gradientes

- [x] 7.1. Implementar método `backward(actual_target)` na classe `Network`.
- [x] 7.2. Calcular o erro delta da camada de saída ($\delta^{(L)}$):
  - [x] 7.2.1. Para Sigmoide + BCE: $\delta^{(L)} = \hat{y} - y$.
  - [x] 7.2.2. Para Sigmoide + MSE: $\delta^{(L)} = (\hat{y} - y) \cdot \sigma'(z^{(L)})$.
- [x] 7.3. Propagar o erro para trás camada por camada (da penúltima até a primeira oculta):
  $$\delta_j^{(l)} = \left(\sum_k w_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'(z_j^{(l)})$$
- [x] 7.4. Calcular o gradiente em relação aos pesos de cada camada:
  $$\frac{\partial L}{\partial w_{ji}^{(l)}} = \delta_j^{(l)} \cdot a_i^{(l-1)}$$
- [x] 7.5. Calcular o gradiente em relação aos biases de cada camada:
  $$\frac{\partial L}{\partial b_j^{(l)}} = \delta_j^{(l)}$$
- [x] 7.6. Armazenar temporariamente os gradientes calculados para aplicação pelo otimizador.
- [x] 7.7. **Verificação de Gradientes (Gradient Checking)**:
  - [x] 7.7.1. Implementar teste de diferenças finitas: $\frac{\partial L}{\partial w} \approx \frac{L(w+\epsilon) - L(w-\epsilon)}{2\epsilon}$.
  - [x] 7.7.2. Comparar o gradiente analítico com o numérico e garantir erro relativo $< 10^{-5}$ em `mlp_engine/test/mlp/gradient_check_test.rb`.

---

## ⚙️ Fase 8: Otimização e Atualização de Pesos (`mlp_engine/lib/mlp/optimizers.rb`)

- [x] 8.1. Criar módulo/classe `SGD` (Stochastic Gradient Descent).
- [x] 8.2. Atualizar parâmetros imediatamente após cada amostra:
  $$w_{ji} \leftarrow w_{ji} - \eta \cdot \frac{\partial L}{\partial w_{ji}}, \quad b_j \leftarrow b_j - \eta \cdot \frac{\partial L}{\partial b_j}$$
- [x] 8.3. Implementar suporte a **Mini-Batch Gradient Descent**: acumular gradientes em lotes (ex: 16 ou 32) e aplicar a média.
- [x] 8.4. Implementar suporte a **Momentum** (opcional para aceleração de convergência):
  $$v \leftarrow \beta \cdot v + \eta \cdot \nabla L, \quad \theta \leftarrow \theta - v$$
- [x] 8.5. Implementar suporte a decaimento de taxa de aprendizado (*learning rate decay*).

---

## 🧪 Fase 9: Teste de Convergência no Problema do XOR

- [x] 9.1. Criar `mlp_engine/test/mlp/xor_test.rb`.
- [x] 9.2. Instanciar rede com topologia `[2, 4, 1]` (2 entradas, 4 neurônios ocultos, 1 saída).
- [x] 9.3. Treinar com a tabela da verdade do XOR: $(0,0)\to 0, (0,1)\to 1, (1,0)\to 1, (1,1)\to 0$.
- [x] 9.4. Verificar convergência em menos de 10.000 épocas com perda média $< 0.05$.
- [x] 9.5. Validar que as previsões finais arredondadas batem 100% com a verdade do XOR.

---

## 📈 Fase 10: Loop de Treinamento e Monitoramento

- [x] 10.1. Criar o método `train(train_data, val_data, epochs, learning_rate, batch_size, ...)` em `Network`.
- [x] 10.2. Embaralhar os dados de treino deterministicamente a cada nova época (*Epoch Shuffle*).
- [x] 10.3. Calcular e registrar a perda e acurácia média de Treino a cada época.
- [x] 10.4. Calcular e registrar a perda e acurácia média de Validação/Teste a cada época.
- [x] 10.5. Implementar **Early Stopping**: interromper o treino se a perda de validação não melhorar após $N$ épocas consecutivas (*patience*).
- [x] 10.6. Implementar exibição de progresso no terminal com formatação limpa (barra de progresso ou logs a cada $K$ épocas).

---

## 📤 Fase 11: Exportação de Resultados para `output/`

- [x] 11.1. Criar o módulo `Exporter` em `mlp_engine/lib/evaluation/exporter.rb`.
- [x] 11.2. Exportar `output/historico_treinamento.csv` contendo as colunas: `epoch,train_loss,val_loss,train_acc,val_acc`.
- [x] 11.3. Exportar `output/metricas_finais.json` contendo:
  - `confusion_matrix`: `tp`, `fp`, `tn`, `fn`.
  - `metrics`: `accuracy`, `precision`, `recall`, `f1_score`, `threshold`.
  - `hyperparameters`: `epochs`, `learning_rate`, `topology`, `loss_function`.
- [x] 11.4. Exportar `output/predicoes_jogadores.csv` contendo:
  `Player,Tm,Pos,PTS,MP,Real_Performance,Predicted_Probability,Predicted_Class,Correct`.
- [x] 11.5. Exportar `output/modelo_treinado.json` contendo:
  - Topologia da rede (`[input_size, hidden_sizes..., output_size]`).
  - Matrizes completas de pesos sinápticos e vetores de bias de cada camada.
  - Parâmetros estatísticos de normalização (`min_values` e `max_values` por feature) para permitir inferência imediata em novos dados sem re-treino.
- [x] 11.6. Implementar métodos `Network#save_json(filepath)` e `Network.load_json(filepath)` com testes unitários em `mlp_engine/test/mlp/serialization_test.rb`.
- [x] 11.7. Validar que todos os arquivos CSV e JSON gerados em `output/` estão íntegros e podem ser lidos sem erro de sintaxe.

---

## 📊 Fase 12: Matriz de Confusão e Métricas Artesanais (`mlp_engine/lib/evaluation/`)

### 12.1 Matriz de Confusão
- [x] 12.1.1. Criar a classe `ConfusionMatrix` em `mlp_engine/lib/evaluation/confusion_matrix.rb`.
- [x] 12.1.2. Implementar contagem manual de Verdadeiros Positivos (TP): $y = 1 \land \hat{y} \ge \theta$.
- [x] 12.1.3. Implementar contagem manual de Falsos Positivos (FP): $y = 0 \land \hat{y} \ge \theta$.
- [x] 12.1.4. Implementar contagem manual de Verdadeiros Negativos (TN): $y = 0 \land \hat{y} < \theta$.
- [x] 12.1.5. Implementar contagem manual de Falsos Negativos (FN): $y = 1 \land \hat{y} < \theta$.
- [x] 12.1.6. Garantir que $TP + FP + TN + FN == \text{total de amostras de teste}$.

### 12.2 Fórmulas Primitivas de Avaliação
- [x] 12.2.1. Criar a classe `Metrics` em `mlp_engine/lib/evaluation/metrics.rb`.
- [x] 12.2.2. Implementar **Acurácia**: $\frac{TP + TN}{TP + TN + FP + FN}$.
- [x] 12.2.3. Implementar **Precisão**: $\frac{TP}{TP + FP}$ (com retorno seguro $0.0$ se divisor for zero).
- [x] 12.2.4. Implementar **Recall (Sensibilidade)**: $\frac{TP}{TP + FN}$ (com retorno seguro $0.0$ se divisor for zero).
- [x] 12.2.5. Implementar **F1-Score**: $2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$ (retorno seguro $0.0$ se soma for zero).
- [x] 12.2.6. Implementar testes unitários em `mlp_engine/test/evaluation/metrics_test.rb`.

### 12.3 Calibração de Limiar (Threshold Tuning)
- [x] 12.3.1. Criar a classe `ThresholdTuner` em `mlp_engine/lib/evaluation/threshold_tuner.rb`.
- [x] 12.3.2. Varrer limiares de $0.05$ até $0.95$ com passo de $0.05$.
- [x] 12.3.3. Computar a Matriz de Confusão e F1-Score para cada valor de limiar.
- [x] 12.3.4. Identificar o limiar ótimo que maximiza o F1-Score para a classe minoritária `Good` (~8,3%).
- [x] 12.3.5. Comparar os resultados do limiar padrão ($0.50$) contra o limiar ótimo calibrado.

---

## 🔍 Fase 13: Interpretação e Importância de Atributos

- [x] 13.1. Criar a classe `FeatureImportance` em `mlp_engine/lib/evaluation/feature_importance.rb`.
- [x] 13.2. Implementar cálculo da soma ponderada dos pesos absolutos da primeira camada: $I_i = \sum_{j} |w_{ji}^{(1)}|$.
- [x] 13.3. Implementar análise de sensibilidade via perturbação de features ($\pm 10\%$).
- [x] 13.4. Gerar ranking ordenado dos atributos de maior impacto na previsão de jogadores `Good`.
- [x] 13.5. Confrontar os atributos mais relevantes com as conclusões práticas do basquete da NBA (PTS, MP, eFG%, etc.).

---

## 🚀 Fase 14: Scripts Executáveis de Linha de Comando (`mlp_engine/bin/`)

- [x] 14.1. Criar `mlp_engine/bin/run_audit.rb`:
  - Carrega dataset, exibe linhas, contagens de classes, nulos e casos de `TOT`.
- [x] 14.2. Criar `mlp_engine/bin/train.rb`:
  - Executa pipeline completo de dados, treina a rede neural, exibe perdas e salva arquivos em `output/`.
  - Suporta flags de linha de comando (`--epochs`, `--lr`, `--hidden`, `--seed`).
- [x] 14.3. Criar `mlp_engine/bin/evaluate.rb`:
  - Lê os resultados salvos, exibe matriz de confusão formatada no terminal e tabela de varredura de threshold.
- [x] 14.4. Tornar os scripts executáveis (`chmod +x mlp_engine/bin/*.rb`).

---

## 🎨 Fase 15: Aplicação Visual em Ruby on Rails + TailwindCSS (`dashboard/`)

> [!NOTE]
> Esta fase será iniciada estritamente após o motor `mlp_engine/` estar 100% funcional e com todos os testes passando.

- [x] 15.1. Criar a aplicação Rails local em `dashboard/` com comando não-interativo: `rails new dashboard --css=tailwind --minimal --skip-active-record --skip-test`.
- [x] 15.2. Configurar o TailwindCSS localmente sem dependências externas de CDN.
- [x] 15.3. Criar leitor/serviço `ResultsLoader` no Rails para consumir os dados da pasta compartilhada `../output/`:
  - `historico_treinamento.csv`
  - `metricas_finais.json`
  - `predicoes_jogadores.csv`
- [x] 15.4. Criar tela de **Visão Geral (Dashboard Home)**:
  - Cards com métricas principais (Acurácia, Precisão, Recall, F1-Score, Total de Atletas).
  - Tabela visual da Matriz de Confusão formatada com cores do Tailwind.
- [x] 15.5. Criar tela de **Curvas de Aprendizado**:
  - Gráfico interativo ou vetorial da evolução da perda (Train Loss vs Val Loss) e Acurácia por época.
- [x] 15.6. Criar tela de **Exploração de Jogadores**:
  - Tabela paginada com busca e filtros por classe (Verdadeiros Positivos, Falsos Positivos, etc.).
  - Destaque visual para estrelas classificadas como `Good` e casos limítrofes.
- [x] 15.7. Criar tela de **Calibração de Limiar (Threshold)**:
  - Slider ou seletor dinâmico que recalcula as métricas visuais conforme o limiar se altera.
- [x] 15.8. Implementar **File Observer / Monitor de Arquivos em `output/`**:
  - Criar mecanismo de observação (via Stimulus com polling inteligente de `mtime`/checksum ou Turbo Streams) que monitora modificações em `../output/historico_treinamento.csv`, `../output/metricas_finais.json` e `../output/predicoes_jogadores.csv`.
- [x] 15.9. Implementar **Atualização Reativa em Tempo Real**:
  - Atualizar automaticamente gráficos, cards de métricas e tabelas na tela do navegador assim que novos arquivos forem gravados em `output/` (sem exigir recarregamento manual da página pelo usuário).
- [x] 15.10. Validar a execução local do Rails (`bin/dev` ou `rails server`) rodando em `http://localhost:3000` e testar a atualização reativa disparada por um novo treinamento.

---

## 📝 Fase 16: Documentação Final e Relatório Acadêmico

- [x] 16.1. Elaborar `documentation/relatorio_final.md` contendo todos os 5 tópicos obrigatórios exigidos pelo professor:
  - [x] 16.1.1. Item 1: Preparação e Pré-processamento dos Dados (limpeza, TOT, normalização, split estratificado).
  - [x] 16.1.2. Item 2: Implementação do Modelo MLP (arquitetura, neurônios, ativações e derivadas, funções de perda).
  - [x] 16.1.3. Item 3: Treinamento e Convergência (curvas de loss, backpropagation, gradientes).
  - [x] 16.1.4. Item 4: Avaliação e Ajuste de Hiperparâmetros (matriz de confusão manual, acurácia, recall, precisão, F1, threshold tuning).
  - [x] 16.1.5. Item 5: Interpretação, Importância das Variáveis e Conclusão.
- [x] 16.2. Elaborar `documentation/roteiro_apresentacao_slides.md`:
  - Roteiro slide-a-slide com divisões de fala para Izabelle Machado Bof, João Pedro Corso de Oliveira e Rafael Rossa.
- [x] 16.3. Validar consistência entre o relatório, o código-fonte e os resultados salvos em `output/`.

---

## 🏆 Fase 17: Verificação Final e Testes de Gradiente

- [x] 17.1. Executar bateria completa de testes: `ruby -Imlp_engine/lib mlp_engine/test/test_suite.rb` com 100% de sucesso.
- [x] 17.2. Testar execução de ponta a ponta no Linux (Kubuntu/Fedora) e no Windows (PowerShell/WSL2).
- [x] 17.3. Confirmar que nenhuma biblioteca de Machine Learning externa foi adicionada ou importada.
- [x] 17.4. Confirmar que todo o código-fonte em `mlp_engine/` possui comentários didáticos completos explicando a matemática e a lógica para qualquer leitor.
- [x] 17.5. Garantir que todos os itens deste checklist estejam devidamente assinalados com `[x]`.
