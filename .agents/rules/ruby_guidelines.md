# Diretrizes de Desenvolvimento em Ruby Puro

Este guia define as boas práticas para o código Ruby deste projeto.

## 1. Princípios de Arquitetura
- **Simplicidade (KISS)**: Ruby Puro sem Rails e sem bibliotecas de ML pesadas.
- **Responsabilidade Única (SRP)**: Cada classe deve ser responsável por uma tarefa bem definida (ex: cálculo de ativação isolado da representação de camada).
- **Legibilidade e Idiomática**:
  - Prefira blocos funcionais (`map`, `reduce`/`inject`, `select`, `each_with_index`) a loops imperativos `for` e `while`, exceto em laços de treinamento onde performance de época exigir medição direta.
  - Métodos curtos e expressivos.
  - Utilize `attr_reader` e `attr_accessor` de maneira consciente.

## 2. Aritmética e Performance Numérica
- Para cálculos de somatório ponderado em arrays:
  ```ruby
  # Eficiente e limpo em Ruby puro:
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
├── mlp_engine/              # Motor da Rede Neural em Ruby Puro
│   ├── bin/                 # Scripts executáveis de linha de comando
│   │   ├── train.rb
│   │   └── evaluate.rb
│   ├── lib/                 # Código fonte da biblioteca
│   │   ├── mlp/             # Núcleo da rede neural (Network, Layer, etc.)
│   │   ├── data/            # Carregamento e tratamento de dados NBA
│   │   └── evaluation/      # Métricas e matriz de confusão
│   └── test/                # Testes automatizados unitários
├── dashboard/               # Interface visual dedicada (Rails + Tailwind, futura)
├── output/                  # Pasta compartilhada na raiz (CSVs e JSONs gerados)
├── documentation/           # Documentação do projeto, dataset e relatórios
└── .agents/                 # Skills e regras para Antigravity e assistentes
```
