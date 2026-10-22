# 🏀 Rede Neural MLP em Ruby Puro: Previsão de Desempenho de Atletas da NBA

<p align="center">
  <img src="https://img.shields.io/badge/Ruby-4.0.2%2B-red.svg?style=for-the-badge&logo=ruby&logoColor=white" alt="Ruby" />
  <img src="https://img.shields.io/badge/ML%20do%20Zero-Sem%20Bibliotecas-blue.svg?style=for-the-badge" alt="From Scratch" />
  <img src="https://img.shields.io/badge/Arquitetura-MLP%20(Backprop)-darkgreen.svg?style=for-the-badge" alt="MLP" />
  <img src="https://img.shields.io/badge/OS-Kubuntu%20|%20Fedora%20|%20Windows-blueviolet.svg?style=for-the-badge" alt="Multiplataforma" />
  <img src="https://img.shields.io/badge/Dataset-NBA%20Player%20Stats-orange.svg?style=for-the-badge" alt="NBA" />
  <img src="https://img.shields.io/badge/Acad%C3%AAmico-UCS-purple.svg?style=for-the-badge" alt="UCS" />
</p>

---

## 📌 Sumário
- [Sobre o Projeto](#-sobre-o-projeto)
- [Principais Destaques](#-principais-destaques)
- [O Desafio do Dataset da NBA](#-o-desafio-do-dataset-da-nba)
- [Arquitetura da Rede Neural (MLP)](#-arquitetura-da-rede-neural-mlp)
- [Estrutura do Repositório](#-estrutura-do-repositório)
- [Guia Rápido de Instalação e Execução](#-guia-rápido-de-instalação-e-execução)
- [Fundamentação Matemática Descomplicada](#-fundamentação-matemática-descomplicada)
- [Métricas de Avaliação e Desbalanceamento](#-métricas-de-avaliação-e-desbalanceamento)
- [Suporte a Agentes de IA e IDEs](#-suporte-a-agentes-de-ia-e-ides)
- [Documentação e Planejamento](#-documentação-e-planejamento)
- [Licença e Autoria](#-licença-e-autoria)

---

## 🎯 Sobre o Projeto

Este projeto consiste na implementação manual e artesanal de uma **Rede Neural Artificial do tipo Perceptron Multicamadas (Multi-Layer Perceptron — MLP)** desenvolvida em **Ruby puro (Standard Library)**, sem uso de Ruby on Rails e sem qualquer framework ou biblioteca especializada de Machine Learning (como Scikit-Learn, PyTorch, TensorFlow ou Rumale).

O modelo tem a missão de prever se um jogador de basquete da NBA pertence à categoria **`Good`** (atletas de alto impacto e estrelas da liga) ou **`Bad`** (jogadores com papel secundário ou minutagem reduzida), utilizando estatísticas clássicas e avançadas de jogo (minutos, pontos, rebotes, assistências, aproveitamentos de arremesso, etc.).

---

## ✨ Principais Destaques

- 🧠 **Engenharia de Machine Learning Artesanal**: Todo o fluxo — desde a combinação linear dos neurônios, funções de ativação, cálculo de gradientes por retropropagação (*backpropagation*) até a descida do gradiente — foi implementado em Ruby puro.
- 🚫 **Zero Dependências Externas de ML**: Respeito estrito aos requisitos acadêmicos da Universidade de Caxias do Sul (UCS) e orientações do professor.
- 🛡️ **Integridade e Prevenção de Data Leakage**: Tratamento cuidadoso de transferências de atletas no meio da temporada (`Tm == 'TOT'`), impedindo que o mesmo jogador apareça duplicado em treino e teste.
- ⚖️ **Estratégia para Desbalanceamento Crítico**: Tratamento da proporção assimétrica (~8,3% de positivos) através de **divisão estratificada** e calibração de **limiar de decisão (threshold tuning)**.
- 💻 **Suporte Multiplataforma**: Compatível e testado para **Linux (Kubuntu 26.04, Fedora 44)** com `rbenv` e **Windows (10 e 11)** nativo ou via WSL2.
- 📊 **Exportação CSV & Dashboard Reativo (Rails + Tailwind)**: Históricos e métricas gravados em `output/`; interface visual dedicada em `dashboard/` com **File Observer** que atualiza gráficos, matriz de confusão e tabelas automaticamente em tempo real sempre que um novo treino for executado.
- 🤖 **Pronto para IA e Pair Programming**: Estruturado com regras, skills e instruções compatíveis nativamente com **Antigravity** e **VS Code** (GitHub Copilot, Cursor, etc.).

---

## 📊 O Desafio do Dataset da NBA

O arquivo [`documentation/dataset.csv`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/dataset.csv) contém dados consolidados da temporada com 31 atributos por jogador.

### Distribuição da Variável Alvo (`Performance`)

```text
Total de instâncias válidas: 622
┌───────────────────────────┬──────────────┬────────────┐
│ Classe                    │ Quantidade   │ Proporção  │
├───────────────────────────┼──────────────┼────────────┤
│ Bad  (Desempenho Comum)   │ 570          │ 91.64%     │
│ Good (Elite / Alto Impacto│ 52           │ 8.36%      │
└───────────────────────────┴──────────────┴────────────┘
```

> [!WARNING]
> **A Armadilha da Acurácia:**  
> Se um modelo simplesmente prever `Bad` para 100% dos casos, ele terá **91,64% de acurácia**, mas será completamente inútil! Por isso, o projeto foca rigorosamente em **Recall**, **Precisão**, **F1-Score** e na matriz de confusão.

### Atributos em Destaque
- **Volume & Tempo**: `MP` (minutos por jogo), `G` (jogos), `GS` (titularidades).
- **Arremessos & Eficiência**: `FG%`, `3P%`, `2P%`, `eFG%` (aproveitamento efetivo ponderado), `FT%`.
- **Produção Ofensiva/Defensiva**: `PTS` (pontos), `TRB` (rebotes totais), `AST` (assistências), `STL` (roubos), `BLK` (tocos).
- **Erros & Negativos**: `TOV` (perdas de posse), `PF` (faltas pessoais).

---

## 🧠 Arquitetura da Rede Neural (MLP)

```mermaid
graph LR
    subgraph Entrada [Camada de Entrada]
        X1["PTS (Pontos)"]
        X2["MP (Minutos)"]
        X3["eFG% (Eficiência)"]
        X4["AST, TRB, STL..."]
        X5["Pos_PG ... Pos_C"]
    end

    subgraph Oculta [Camada Oculta - 16 Neurônios]
        H1["Neuron 1 (ReLU/Sigmoid)"]
        H2["Neuron 2 (ReLU/Sigmoid)"]
        H3["..."]
        H4["Neuron 16"]
    end

    subgraph Saida [Camada de Saída]
        Y["Probabilidade de ser 'Good'<br/>(Ativação Sigmoide)"]
    end

    Entrada --> Oculta
    Oculta --> Saida
```

### O Ciclo de Treinamento
1. **Feedforward**: Propagação das características de entrada através das sinapses ($z = W \cdot x + b$) com ativações não-lineares.
2. **Cálculo da Perda (Loss)**: Comparação entre a predição $\hat{y}$ e o rótulo real $y$ usando Entropia Cruzada Binária (BCE) ou Erro Quadrático Médio (MSE).
3. **Retropropagação (Backpropagation)**: Aplicação da regra da cadeia para calcular os gradientes do erro em relação a cada peso e bias da rede.
4. **Descida do Gradiente**: Ajuste dos parâmetros na direção oposta ao gradiente ponderado pela taxa de aprendizado $\eta$.

---

## 📁 Estrutura do Repositório

```text
Rede-Neural-MLP/
├── mlp_engine/                  # Motor da Rede Neural em Ruby Puro
│   ├── bin/                     # Scripts executáveis (train.rb, evaluate.rb)
│   ├── lib/                     # Biblioteca modular (data, mlp, evaluation)
│   └── test/                    # Testes automatizados unitários
├── output/                      # Pasta compartilhada na raiz (CSVs e JSONs para a interface)
│   ├── historico_treinamento.csv # Histórico de perdas e acurácias
│   ├── metricas_finais.json     # Matriz de confusão e métricas
│   ├── predicoes_jogadores.csv  # Previsões individuais dos atletas
│   ├── modelo_treinado.json     # Pesos e parâmetros serializados para inferência
│   └── execution.log            # Logs operacionais e diagnóstico de erros
├── dashboard/                   # Aplicação visual em Ruby on Rails + Tailwind (futura)
├── documentation/               # Documentação analítica, guias e dataset
│   ├── Definicao.md             # Proposta acadêmica original da disciplina
│   ├── dataset.csv              # Base de dados oficial dos jogadores da NBA
│   ├── guia_instalacao_e_execucao.md # Guia completo para Linux e Windows
│   └── analise_sequencial_detalhada_mlp.md # Planejamento micro-granular
├── .agents/                     # Sistema de Customização do Antigravity
│   ├── rules/                   # Regras de código Ruby e integridade de dados
│   └── skills/                  # Skills modulares (Pipeline, MLP Engine, Métricas)
├── .github/                     # Instruções específicas para GitHub Copilot
│   └── copilot-instructions.md
├── .vscode/                     # Configurações e tarefas de execução no VS Code
│   ├── settings.json
│   └── tasks.json
├── AGENTS.md                    # Diretrizes universais para assistentes de IA
├── GEMINI.md                    # Configurações de contexto para Google Antigravity
└── README.md                    # Este arquivo de apresentação e guia
```

---

## 🚀 Guia Rápido de Instalação e Execução

### Pré-requisitos e Instalação Multiplataforma
O projeto roda em **Linux (Kubuntu 26.04, Fedora 44)** e **Windows (10 e 11)**.  
👉 **Veja o passo a passo completo no guia:** **[`documentation/guia_instalacao_e_execucao.md`](documentation/guia_instalacao_e_execucao.md)**.

### 1. Verificar o Ambiente
```bash
ruby -v
# Exemplo de saída: ruby 4.0.2 (...) +PRISM [x86_64-linux]
```

### 2. Executar a Auditoria dos Dados da NBA
Para inspecionar as estatísticas da base e a distribuição das classes:
```bash
ruby -r csv -e '
rows = CSV.read("documentation/dataset.csv", headers: true)
puts "Linhas carregadas: #{rows.size}"
counts = Hash.new(0)
rows.each { |r| counts[r["Performance"]] += 1 }
puts "Distribuição: #{counts.inspect}"
'
```

### 3. Executar Tarefas via VS Code
Se estiver utilizando o **VS Code**, basta abrir a paleta de comandos (`Ctrl+Shift+P` ou `F1`), digitar `Tasks: Run Task` e escolher:
- `Audit Dataset`: Audita as instâncias e colunas do CSV;
- `Train Neural Network`: Inicia o processo de treinamento;
- `Run Tests`: Executa a bateria de testes unitários.

---

## 📐 Fundamentação Matemática Descomplicada

### 1. Neurônio e Combinação Linear
Para cada neurônio $j$ em uma camada:
$$z_j = \sum_{i=1}^{n} w_{ji} \cdot a_i + b_j$$

### 2. Função de Ativação Sigmoide
Garante que a saída fique restrita ao intervalo contínuo $(0, 1)$, interpretável como a probabilidade de o jogador ser `Good`:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
Sua derivada possui a elegante propriedade:
$$\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$$

### 3. Função de Perda (Entropia Cruzada Binária com Estabilidade Numérica)
$$L = - \left[ y \cdot \ln(\hat{y} + \epsilon) + (1 - y) \cdot \ln(1 - \hat{y} + \epsilon) \right]$$
Onde $\epsilon = 10^{-15}$ protege contra indefinições matemáticas quando $\hat{y} \to 0$ ou $\hat{y} \to 1$.

### 4. Retropropagação do Gradiente (Backpropagation)
- Erro no neurônio de saída: $\delta_{out} = \hat{y} - y$
- Erro nos neurônios ocultos: $\delta_j = \left( \sum_k w_{kj} \delta_k \right) \cdot \sigma'(z_j)$
- Ajuste dos pesos sinápticos: $w_{ji} \leftarrow w_{ji} - \eta \cdot (\delta_j \cdot a_i)$

---

## 📈 Métricas de Avaliação e Desbalanceamento

A avaliação do modelo é realizada de forma totalmente manual, construindo a **Matriz de Confusão**:

```text
                  PREVISTO: Good       PREVISTO: Bad
REAL: Good       Verdadeiro Positivo   Falso Negativo (Grave!)
REAL: Bad        Falso Positivo        Verdadeiro Negativo
```

- **Acurácia**: Proporção global de acertos (cuidado com viés!).
- **Precisão**: De todos os que o modelo disse ser `Good`, quantos realmente são?
- **Recall (Sensibilidade)**: De todos os atletas que eram de fato `Good`, quantos o modelo conseguiu identificar?
- **F1-Score**: Média harmônica entre Precisão e Recall:
  $$\text{F1} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$$

---

## 🤖 Suporte a Agentes de IA e IDEs

O repositório foi construído para máxima ergonomia ao programar em par com assistentes de IA:
- **Google Antigravity**: Lê automaticamente o diretório `.agents/` (regras em `.agents/rules/` e cheatsheets operacionais em `.agents/skills/`), além do arquivo [`GEMINI.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/GEMINI.md).
- **VS Code & GitHub Copilot**: Carrega as orientações contextuais em [`.github/copilot-instructions.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/.github/copilot-instructions.md) e tarefas em [`.vscode/tasks.json`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/.vscode/tasks.json).
- **Padrão Aberto `AGENTS.md`**: Serve como fonte primária de verdade em qualquer assistente moderno.

---

## 📚 Documentação e Planejamento

- 👉 **[`documentation/analise_sequencial_detalhada_mlp.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/analise_sequencial_detalhada_mlp.md)**: Detalhamento teórico das fases, fórmulas matemáticas e critérios de aceitação.
- 👉 **[`documentation/checklist_tarefas_implementacao.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/checklist_tarefas_implementacao.md)**: Checklist atômico de acompanhamento das micro-tarefas (marcado progressivamente pelo agente até a conclusão total).
- 👉 **[`documentation/guia_instalacao_e_execucao.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/guia_instalacao_e_execucao.md)**: Guia completo para instalação do Ruby (Kubuntu, Fedora, Windows) e execução dos scripts.

---

## 👥 Autoria e Contexto Acadêmico

Desenvolvido para fins acadêmicos na disciplina de Inteligência Artificial / Redes Neurais da **Universidade de Caxias do Sul (UCS)**.

### Integrantes do Grupo:
- **Izabelle Machado Bof**
- **João Pedro Corso de Oliveira**
- **Rafael Rossa**

---

## 📄 Licença

Este projeto está sob a licença [MIT](LICENSE).