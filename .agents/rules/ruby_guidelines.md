# Diretrizes de Desenvolvimento em Ruby

Este guia define as boas práticas para o código Ruby deste projeto.

## 1. Princípios de Arquitetura
- **Simplicidade (KISS)**: Ruby (Standard Library) sem bibliotecas externas de Machine Learning.
- **Responsabilidade Única (SRP)**: Cada classe deve ser responsável por uma tarefa bem definida (ex: cálculo de ativação isolado da representação de camada).
- **Legibilidade e Idiomática**:
  - Prefira blocos funcionais (`map`, `reduce`/`inject`, `select`, `each_with_index`) a loops imperativos `for` e `while`, exceto em laços de treinamento onde performance de época exigir medição direta.
  - Métodos curtos e expressivos.
  - Utilize `attr_reader` e `attr_accessor` de maneira consciente.

## 2. Aritmética e Performance Numérica
- Para cálculos de somatório ponderado em arrays:
  ```ruby
  # Eficiente e limpo em Ruby:
  def dot_product(vec_a, vec_b)
    vec_a.zip(vec_b).sum { |a, b| a * b }
  end
  ```
- Para evitar estouro numérico (overflow/underflow) em funções exponenciais e logarítmicas:
  ```ruby
  def safe_log(x, epsilon = 1e-15)
    Math.log([x, epsilon].max)
  end

  def sigmoid(z)
    # Clamp z para evitar Math::exp overflow
    z_clamped = [[z, -500.0].max, 500.0].min
    1.0 / (1.0 + Math.exp(-z_clamped))
  end
  ```

## 3. Estrutura de Diretórios Recomendada
```text
.
├── mlp_engine/              # Motor da Rede Neural em Ruby (Standard Library)
│   ├── bin/                 # Scripts executáveis de linha de comando
│   │   ├── train.rb
│   │   └── evaluate.rb
│   ├── lib/                 # Código fonte da biblioteca
│   │   ├── mlp/             # Núcleo da rede neural (Network, Layer, etc.)
│   │   ├── data/            # Carregamento e tratamento de dados NBA
│   │   └── evaluation/      # Métricas e matriz de confusão
│   └── test/                # Testes automatizados unitários
├── dashboard/               # Interface visual dedicada (Rails + Tailwind)
├── output/                  # Pasta compartilhada na raiz (CSVs e JSONs gerados)
├── documentation/           # Documentação do projeto, dataset e relatórios
└── .agents/                 # Skills e regras para Antigravity e assistentes
```

## 4. Padrão de Documentação Didática (Acessível a Não-Rubistas)
O código deve ser autodescritivo e didático. Toda pessoa, mesmo sem experiência com Ruby, deve ser capaz de ler e compreender o que cada método faz e por que a matemática foi calculada daquela forma:
- **Docstrings no formato YARD/Explicativo**:
  ```ruby
  # Calcula a ativação de um neurônio aplicando a função Sigmoide sobre a combinação linear z.
  #
  # Fórmula Matemática:
  #   a = 1 / (1 + e^(-z))
  #
  # Onde:
  #   z: soma ponderada das entradas somada ao bias (z = W · x + b)
  #
  # @param z [Float] O valor linear antes da função de ativação
  # @return [Float] A ativação calculada no intervalo (0.0, 1.0)
  def sigmoid(z)
    # Evita estouro aritmético (overflow de exp) limitando z entre -500.0 e 500.0
    z_clamped = [[z, -500.0].max, 500.0].min
    1.0 / (1.0 + Math.exp(-z_clamped))
  end
  ```
- **Comentários de Fluxo**: Em transformações de matrizes e vetores, documentar as dimensões (ex: `# [batch_size, input_dim] x [input_dim, output_dim] -> [batch_size, output_dim]`).

## 5. Padrão de Confiabilidade e Rigor Matemático
- **Tolerância Zero a Flakiness**: Toda computação pseudo-aleatória deve receber um gerador instanciado com `Random.new(seed)`.
- **Checagens de Sanidade**: Adicione `assert_finite!` para detectar imediatamente `NaN` ou `Infinity`.
- **Acompanhamento no Checklist**: A cada micro-passo concluído, marcar `- [x]` no arquivo `documentation/checklist_tarefas_implementacao.md`. Nunca apagar itens da lista.

## 6. Tratamento de Exceções Robusto e Sistema de Logs de Execução
- **Hierarquia de Erros**:
  ```ruby
  module MLPEngine
    class Error < StandardError; end
    class DataValidationError < Error; end
    class DimensionMismatchError < Error; end
    class NumericalInstabilityError < Error; end
    class FileIOError < Error; end
  end
  ```
- **Logging Estruturado com Stdlib (Execução e Erro)**:
  ```ruby
  require 'logger'
  # Grava em output/execution.log e também pode emitir no console
  logger = Logger.new(File.join(__dir__, '../../output/execution.log'), 'daily')
  logger.formatter = proc do |severity, datetime, progname, msg|
    "[#{datetime.strftime('%Y-%m-%d %H:%M:%S')}] [#{severity}] #{msg}\n"
  end
  ```
- **O que deve ser registrado nos logs**:
  - `INFO`: Início e término de etapas (carregamento do CSV, número de linhas e colunas, descarte de nulos, instâncias em treino/teste, inicialização da rede, semente, evolução das épocas de treinamento, resumo das métricas finais e confirmação de arquivos exportados em `output/`).
  - `WARN`: Casos anômalos não-críticos (ex: classes com poucas amostras, limiares atípicos).
  - `ERROR` e `FATAL`: Detalhes de exceções capturadas com mensagens contextuais e stack traces.
- **Captura e Enriquecimento Contextual**: Em blocos `begin/rescue`, sempre logar o erro e relançar com o contexto operacional (ex: linha da base, época ou dimensão da camada). Nunca engolir exceções com `rescue nil`.

## 7. Diretriz de Redação e Tom de Comunicação
É terminantemente proibido utilizar expressões pretensiosas ou desproporcionais como "Ruby Puro", "Nível NASA" ou "Padrão NASA" nos códigos-fonte, comentários, relatórios, apresentações ou interfaces. O projeto utiliza a Standard Library do Ruby e verificação analítica rigorosa, mas isso deve ser descrito de forma sóbria, objetiva e profissional.

