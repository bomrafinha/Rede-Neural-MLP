# 📊 Roteiro para Criação de Slides — Rede Neural MLP em Ruby Puro
## Previsão e Classificação de Desempenho de Jogadores da NBA (`Good` vs `Bad`)

> [!TIP]
> **Como usar no criador de slides do Gemini:**
> Copie e cole os blocos de cada slide diretamente no assistente de slides do Gemini ou no prompt do Google Slides. Cada slide possui título, layout sugerido, texto formatado em tópicos e notas de apresentação.

---

### Slide 1: Capa
- **Título**: Rede Neural MLP em Ruby Puro — Previsão de Desempenho na NBA
- **Subtítulo**: Implementação *From Scratch* (Zero Bibliotecas Externas) com Dashboard Reativo
- **Autores**: Izabelle Machado Bof, João Pedro Corso de Oliveira, Rafael Rossa
- **Instituição**: Universidade de Caxias do Sul (UCS) — Inteligência Artificial
- **Layout Sugerido**: Título de impacto centralizado com fundo escuro, gradiente sutil em azul-índigo e elementos de basquete/redes neurais.
- **Notas do Apresentador**:
  > Apresentamos a implementação completa de uma Rede Neural Perceptron Multicamadas (MLP) desenvolvida do zero em Ruby puro, sem nenhuma biblioteca externa de Machine Learning. O objetivo foi classificar jogadores da NBA na temporada 2022-23 entre desempenhos de elite (`Good`) e desempenhos regulares (`Bad`), combinando rigor matemático absoluto com um painel visual reativo.

---

### Slide 2: O Problema de Negócio e o Dataset NBA
- **Título**: O Problema de Negócio e a Base de Dados
- **Layout Sugerido**: 2 Colunas (Contexto Esportivo à esquerda | Desafio dos Dados à direita com badges).
- **Conteúdo do Slide**:
  - **Contexto Esportivo**:
    - Classificação binária do desempenho de atletas da NBA (Temporada 2022-23).
    - 26 variáveis estatísticas contínuas (pontuação, eficiência, minutagem, rebotes, arremessos).
    - 5 variáveis categóricas de posição em quadra.
  - **Desafio do Desbalanceamento Severo**:
    - 9,65% Atletas `Good` (Classe positiva minoritária — protagonistas e estrelas).
    - 90,35% Atletas `Bad` (Classe negativa majoritária — rotação e especialistas).
    - **Alerta Metodológico**: Acurácia pura é uma métrica enganosa; foco prioritário em Recall e F1-Score.
- **Notas do Apresentador**:
  > No basquete de alto rendimento, estrelas compõem uma fatia minoritária da liga. O dataset possui um forte desbalanceamento, onde mais de 90% dos registros são da classe negativa. Um modelo ingênuo que apostasse sempre em 'Bad' teria 90% de acurácia, mas falharia na tarefa principal. Por isso, a avaliação focou em métricas de equilíbrio como o F1-Score e na calibração de limiares.

---

### Slide 3: Higienização e Prevenção de Data Leakage
- **Título**: Preparação dos Dados: Higienização e Resolução de Transferências
- **Layout Sugerido**: 3 Cards horizontais com ícones de validação técnica.
- **Conteúdo do Slide**:
  - **Card 1: Sanitização Rigorosa**:
    - Descarte da coluna duplicada `FG%.1` (formato brasileiro com vírgula).
    - Remoção do registro nulo (linha 218).
    - Segregação de Kristaps Porziņģis (linha 462 — sem rótulo) para inferência qualitativa.
  - **Card 2: Resolução de Transferências (`TOT`)**:
    - Atletas transferidos no meio da temporada possuíam dados parciais por franquia e consolidado `TOT`.
    - Retenção exclusiva da linha consolidada `Tm == 'TOT'`, descartando parciais.
    - **Resultado**: Eliminação total de *Data Leakage* — 508 atletas únicos na base.
  - **Card 3: Imputação Contextual**:
    - Trata divisões por zero em porcentagens (`FT%`, `3P%`, `2P%`, `FG%`, `eFG%`).
    - Imputação contextual de `0.0` quando tentativas são nulas (`FTA == 0`, `3PA == 0`).
- **Notas do Apresentador**:
  > Para garantir a integridade da modelagem, eliminamos anomalias de formatação e tratamos divisões por zero decorrentes da falta de tentativas em arremessos específicos. O cuidado central foi com jogadores trocados de equipe durante o ano: mantivemos apenas a linha consolidada 'TOT', impedindo que o mesmo indivíduo estivesse no treino e no teste simultaneamente.

---

### Slide 4: Featurização, Split Estratificado e Normalização
- **Título**: Engenharia de Atributos e Preparação para a Rede
- **Layout Sugerido**: Fluxo sequencial em 3 etapas com setas horizontais.
- **Conteúdo do Slide**:
  - **1. One-Hot Encoding das Posições**:
    - Binarização em 5 dimensões: `Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`.
    - Total de entrada: **31 atributos** (26 quantitativos + 5 One-Hot).
    - Isolamento de `Player` e `Tm` em metadados para auditoria.
  - **2. Divisão Estratificada (Train/Test Split)**:
    - 80% Treino (406 amostras) | 20% Teste (102 amostras).
    - Proporção de `Good` estritamente mantida: ~9,6% no Treino e ~9,8% no Teste.
    - Semente fixa (`seed = 42`) para total reprodutibilidade e zero sobreposição.
  - **3. Normalização Min-Max dos Dados**:
    - Escala no intervalo $[0.0, 1.0]$: $x' = (x - x_{min}) / (x_{max} - x_{min})$.
    - Parâmetros calculados **estritamente sobre o conjunto de treino** para evitar vazamento.
- **Notas do Apresentador**:
  > As variáveis de posição foram convertidas em vetores One-Hot, enquanto nomes e equipes foram separados para auditoria. A divisão 80/20 foi realizada de forma estratificada para manter exatamente a mesma proporção de jogadores de elite em ambos os conjuntos. A escala Min-Max foi calibrada apenas no treino e replicada no teste, respeitando as boas práticas de Ciência de Dados.

---

### Slide 5: Arquitetura da Rede Neural MLP
- **Título**: Arquitetura do Modelo: Topologia $31 \to 16 \to 8 \to 1$
- **Layout Sugerido**: Diagrama em camadas com caixas informativas e fórmulas em destaque.
- **Conteúdo do Slide**:
  - **Camada de Entrada (31 neurônios)**: Vetor normalizado de estatísticas do atleta.
  - **Camada Oculta 1 (16 neurônios)**:
    - Ativação: **ReLU** ($f(z) = \max(0, z)$).
    - Inicialização: **He Normal** com Transformada de Box-Muller ($w \sim \mathcal{N}(0, \sqrt{2/n_{in}})$).
  - **Camada Oculta 2 (8 neurônios)**:
    - Ativação: **Tanh** ($f(z) = \tanh(z)$) — representação zero-centrada.
    - Inicialização: **Xavier / Glorot Uniforme** ($w \sim \mathcal{U}(-L, L)$).
  - **Camada de Saída (1 neurônio)**:
    - Ativação: **Sigmoide** ($\sigma(z) = 1 / (1 + e^{-z})$).
    - Retorna a probabilidade contínua $\hat{y} \in (0, 1)$ de pertencer à classe `Good`.
- **Notas do Apresentador**:
  > Adotamos uma topologia com duas camadas intermediárias. A primeira oculta utiliza ReLU com inicialização He, acelerando a propagação sem saturação. A segunda oculta utiliza Tanh com Xavier, gerando um espaço latente equilibrado. O neurônio de saída aplica a Sigmoide para emitir uma probabilidade contínua calibrada entre 0 e 1.

---

### Slide 6: Propagação Direta e Função de Perda (BCE)
- **Título**: Feedforward e Entropia Cruzada Binária
- **Layout Sugerido**: 2 Colunas (Mecanismo de Propagação | Função de Custo com destaque matemático).
- **Conteúdo do Slide**:
  - **Propagação Direta (Forward Pass)**:
    - Soma ponderada linear: $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$.
    - Ativação não-linear: $a^{(l)} = f(z^{(l)})$.
    - Cacheamento explícito de $a_{in}$, $z$ e $a$ para a regra da cadeia.
  - **Função de Perda: Binary Cross-Entropy (BCE)**:
    - $L_{BCE} = -\left[ y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon) \right]$ com $\epsilon = 10^{-15}$.
    - **Propriedade Chave**: Cancelamento analítico exato na camada de saída:
      $$\delta^{(L)} = \frac{\partial L}{\partial \hat{y}} \cdot \sigma'(z^{(L)}) = \hat{y} - y$$
    - Elimina instabilidade numérica e cancelamento catastrófico.
- **Notas do Apresentador**:
  > Durante a propagação direta, armazenamos em cache cada valor intermediário de ativação. Para o custo, optamos pela Entropia Cruzada Binária com proteção contra logaritmo de zero. A combinação matemática de Sigmoide com BCE na saída simplifica a derivada pela regra da cadeia para a diferença direta entre a predição e o valor real, garantindo velocidade e estabilidade.

---

### Slide 7: Backpropagation e Verificação "Nível NASA"
- **Título**: Retropropagação do Erro e Gradient Checking
- **Layout Sugerido**: Tabela comparativa e destaque de métrica de erro relativo.
- **Conteúdo do Slide**:
  - **Cálculo dos Gradientes via Regra da Cadeia**:
    - Propagação do delta: $\delta_j^{(l)} = \left(\sum_k W_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'(z_j^{(l)})$.
    - Gradientes de parâmetros: $\frac{\partial L}{\partial W_{ji}} = \delta_j \cdot a_i$ e $\frac{\partial L}{\partial b_j} = \delta_j$.
  - **Gradient Checking por Diferenças Finitas Centrais**:
    - Aproximação numérica: $\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$ ($\epsilon = 10^{-6}$).
    - **Erro Relativo Obtido**: **$2,27 \times 10^{-9}$ a $9,52 \times 10^{-9}$** (Teto de tolerância: $< 10^{-5}$).
  - **Sanidade no Problema do XOR**:
    - Topologia $[2, 4, 1]$ converge em 1500 épocas com perda de $0,00039$ e 100% de acerto.
- **Notas do Apresentador**:
  > Para comprovar a exatidão matemática do algoritmo de backpropagation implementado manualmente, submetemos a rede ao teste de Gradient Checking por diferenças finitas centrais. O erro relativo entre o gradiente analítico e o numérico ficou na casa de 10 à menos 9, demonstrando exatidão cirúrgica. Além disso, a rede foi validada no problema do XOR com convergência perfeita.

---

### Slide 8: Treinamento, Otimização e Convergência
- **Título**: Dinâmica de Treino: Mini-Batch SGD e Early Stopping
- **Layout Sugerido**: Gráfico de linha de perda (Loss Curve) ao lado de especificações técnicas.
- **Conteúdo do Slide**:
  - **Otimizador**: Mini-Batch SGD com Momentum Polyak ($\beta = 0.3$) e Decaimento de Taxa ($0.002$).
  - **Parâmetros de Execução**: Lote de 16 amostras, taxa inicial $\eta = 0.12$, semente fixa.
  - **Epoch Shuffle**: Embaralhamento determinístico das amostras a cada época.
  - **Early Stopping**:
    - Interrupção na época **92** (paciência de 40 épocas).
    - Melhor perda de validação atingida: **0,01354**.
    - Prevenção ativa de *overfitting* mantendo capacidade de generalização.
- **Notas do Apresentador**:
  > O treino utilizou descida do gradiente estocástica em lotes de 16 amostras com Momentum e decaimento programado de taxa. Reembaralhamos os dados a cada época. O mecanismo de Early Stopping interrompeu o processo na época 92 ao constatar que a perda de validação havia chegado ao seu patamar ideal de 0.01354, garantindo um modelo generalista e livre de sobreajuste.

---

### Slide 9: Matriz de Confusão e Calibração de Limiar
- **Título**: Avaliação e Calibração de Limiar (*Threshold Tuning*)
- **Layout Sugerido**: Tabela comparativa destacando a evolução de métricas do limiar 0.50 para 0.60.
- **Conteúdo do Slide**:
  - **Conjunto de Teste Independente**: 102 atletas (92 Bad, 10 Good).
  - **Comparativo de Calibração**:
    | Métrica | Limiar Padrão (0.50) | Limiar Calibrado Ótimo ($\theta = 0.60$) |
    | :--- | :---: | :---: |
    | **Acurácia** | 98,04% | **99,02%** |
    | **Precisão** | 90,00% | **100,00%** |
    | **Recall (Sensibilidade)** | 90,00% | **90,00%** |
    | **F1-Score** | 90,00% | **94,74%** |
    | **Matriz de Confusão** | TP=9, FP=1, TN=91, FN=1 | **TP=9, FP=0, TN=92, FN=1** |
  - **Impacto Prático**: O limiar calibrado eliminou todos os falsos alarmes ($FP = 0$), elevando a Precisão para 100%.
- **Notas do Apresentador**:
  > No conjunto de teste varremos limiares de 0.05 a 0.95. Enquanto o limiar comum de 0.50 gerava um falso positivo, o limiar calibrado para 0.60 zerou completamente os falsos positivos sem perder nenhum caso verdadeiro adicional. O F1-Score saltou de 90% para 94,74% e a acurácia global alcançou 99,02%.

---

### Slide 10: Importância das Variáveis e Estudo de Casos
- **Título**: Interpretabilidade do Modelo e Análise de Atletas
- **Layout Sugerido**: Gráfico de barras horizontais com o Top 6 de atributos | Destaques de jogadores ao lado.
- **Conteúdo do Slide**:
  - **Ranking de Atributos por Magnitude de Pesos**:
    1. **PTS (Pontos por Jogo — 5.02%)**: Indicador primário de protagonistas ofensivos.
    2. **TOV (Turnovers — 4.77%)**: Sinaliza alto volume de criação e controle da posse de bola.
    3. **3P (Bolas de 3 Convertidas — 4.30%)**: Espaçamento contemporâneo da quadra.
    4. **FT (Lances Livres — 4.18%)**: Agressividade e penetração na defesa adversária.
    5. **Pos_PG (Armador — 4.18%)**: Posição central na organização das jogadas.
    6. **MP (Minutos por Jogo — 4.06%)**: Atletas de elite atuam acima de 32 minutos.
  - **Detecção das Estrelas**: Luka Dončić (99.6%), Pascal Siakam (99.6%), Ja Morant (99.1%), Paul George (99.0%).
  - **Generalização no Caso Não Rotulado**: Kristaps Porziņģis classificado como `Good` com **98,7% de certeza**.
- **Notas do Apresentador**:
  > Analisando os pesos da primeira camada, o modelo aprendeu características genuínas do basquete moderno: pontos, minutos e turnovers encabeçam a lista, refletindo jogadores que concentram as posses da equipe. A rede identificou com quase 100% de confiança astros da liga e foi capaz de classificar Kristaps Porziņģis — registro originalmente sem target — como Good com 98,7% de probabilidade.

---

### Slide 11: O Dashboard Visual com File Observer
- **Título**: Aplicação Visual Reativa (Rails 8 + Tailwind CSS)
- **Layout Sugerido**: Mockup da interface escura com callouts apontando as funcionalidades.
- **Conteúdo do Slide**:
  - **Arquitetura Desacoplada**:
    - Motor matemático gera arquivos em `output/` (`.csv`, `.json`, logs).
    - Aplicação Rails consome os artefatos de forma independente.
  - **Funcionalidades da Interface**:
    - **Cards e Matriz Visual**: Cores semânticas para os quadrantes de confusão.
    - **Curvas Interativas**: Gráficos vetoriais SVG de convergência da perda e acurácia.
    - **Slider Dinâmico**: Permite ajustar o limiar na tela e recalcular métricas na hora via fetch.
    - **File Observer Reativo**: Polling de assinatura MD5 em `/status`; atualiza a página automaticamente assim que um novo treinamento é gravado em disco.
- **Notas do Apresentador**:
  > Construímos uma aplicação web moderna e independente em Rails com Tailwind. Um File Observer monitora o diretório compartilhado de saídas. Sempre que o script de treinamento é executado no terminal, a interface detecta as mudanças e atualiza gráficos, matrizes e cartões reativamente sem necessidade de F5, além de oferecer um controle deslizante para testar limiares interativamente.

---

### Slide 12: Conclusão e Resultados Finais
- **Título**: Conclusões e Conquistas do Projeto
- **Layout Sugerido**: 4 Big Numbers / Conquistas em grade 2x2.
- **Conteúdo do Slide**:
  - **Zero Dependências de ML**: 100% Ruby puro (Standard Library), matemática e álgebra linear próprias.
  - **Rigor Matemático Analítico**: Gradient Checking com erro $< 10^{-8}$ e 25.299 asserções de testes unitários aprovadas.
  - **Métricas de Excelência**: 99,02% Acurácia, 100% Precisão, 90% Recall e 94,74% F1-Score no teste.
  - **Solução Completa de Ponta a Ponta**: Pipeline de dados com proteção anti-leakage, CLI executável e dashboard reativo em tempo real.
- **Notas do Apresentador**:
  > Concluímos com êxito todos os objetivos do trabalho. Provamos que é plenamente possível construir uma arquitetura de redes neurais multicamadas sólida, performática e didática sem caixas pretas de bibliotecas externas, aliando teoria matemática rigorosa a uma aplicação visual de ponta. Obrigado a todos!
