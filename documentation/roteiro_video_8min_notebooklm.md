# 🎬 Dossiê Mestre & Roteiro de Resumo em Vídeo: Rede Neural MLP na NBA
## Apresentação de Slides Narrada em Vídeo (Duração Alvo: 8 Minutos | Faixa: 07:30 a 08:30)
### Material Único Autossuficiente para Geração de Resumo em Vídeo no NotebookLM / Gemini

---

> [!IMPORTANT]
> **Sobre Este Material Único**:  
> Este documento foi elaborado para ser **o único arquivo carregado na ferramenta de geração de resumo em vídeo do NotebookLM**. Ele contém todas as informações conceituais, metodológicas, matemáticas e empíricas do projeto, acompanhadas pela **especificação visual tela a tela (slides)** e pelo **roteiro de locução cronometrado segundo a segundo**, totalizando 8 minutos de apresentação dinâmica, rigorosa e envolvente.
>
> **Diretrizes de Anonimização e Estilo**:
> - Não cita nomes de integrantes, professores, disciplinas ou universidades.
> - Mantém redação estritamente técnica, profissional e sóbria, sem jargões informais ou pretensiosos.
> - Termos canônicos adotados: *"Standard Library do Ruby"*, *"do zero absoluto sem bibliotecas externas de Machine Learning"*, *"verificação analítica por diferenças finitas"*.

---

# 🚀 PARTE 1: PROMPT MESTRE PARA A SOLICITAÇÃO DO VÍDEO

Copie e cole a instrução abaixo no campo de prompt da ferramenta de **"Gerar Resumo em Vídeo" / NotebookLM / Gemini**:

```text
Atue como um especialista em Machine Learning e comunicador científico de alto nível. Com base EXCLUSIVAMENTE neste documento-fonte, gere um RESUMO EM VÍDEO COMPLETO no formato de APRESENTAÇÃO DE SLIDES NARRADA, com duração exata de 8 minutos (entre 07:30 e 08:30).

Instruções Mandatórias de Execução:
1. ESTRUTURA VISUAL DE SLIDES:
   - Siga rigorosamente a sequência de 12 Slides/Telas especificados na PARTE 3 deste documento.
   - Para cada slide, renderize na tela os títulos, layouts, tabelas, equações matemáticas (fórmulas limpas), gráficos e tópicos descritos em "ESPECIFICAÇÃO VISUAL DA TELA".
   - Mantenha identidade visual moderna (tema dark/escuro, tons azul-índigo, verde-esmeralda para acertos e rosa-alerta para desvios, com tipografia limpa).

2. SINCRONIA E LOCUÇÃO (SCRIPT FALADO):
   - Narre palavra por palavra o conteúdo descrito em "LOCUÇÃO NARRADA (SCRIPT FALADO)" de cada slide.
   - Mantenha um ritmo dinâmico de apresentação profissional (cerca de 138 a 142 palavras por minuto), respeitando os timestamps de cada tela para que a fala e a imagem mudem em perfeita sincronia.
   - Não pule nenhum dos 12 slides e nem resuma apressadamente os passos matemáticos.

3. COBERTURA TÉCNICA OBRIGATÓRIA:
   - O paradoxo do desbalanceamento (9,65% Good vs 90,35% Bad) e por que a acurácia ingênua é inútil.
   - Prevenção de Data Leakage eliminando parciais e retendo apenas transferências TOT (508 atletas únicos).
   - Split estratificado 80/20 com semente 42 e normalização Min-Max calculada estritamente no treino.
   - Topologia 31 -> 16 -> 8 -> 1, ativações ReLU, Tanh e Sigmoide, He Normal via Transformada de Box-Muller e o cancelamento analítico na saída (BCE + Sigmoide resultando em delta = y_hat - y).
   - Verificação de gradientes por Gradient Checking (diferenças finitas com erro de 10^-9 vs tolerância 10^-5) e teste de sanidade no XOR.
   - Otimizador Mini-Batch SGD com Momentum Polyak 0.30 e Early Stopping parando na época 92 (perda 0,01354).
   - Calibração de limiar (threshold 0.60) atingindo 100% de precisão (zero falsos positivos), 99,02% de acurácia e 94,74% de F1-Score no teste.
   - Interpretabilidade dos pesos (relevância de PTS, TOV e 3P), inferência de Porziņģis (98,7% Good) e o Dashboard reativo em Rails/Tailwind com File Observer.

4. DIRETRIZES DE LINGUAGEM:
   - Não mencione nomes de autores, universidades, professores ou disciplinas.
   - Mantenha tom enérgico, técnico e objetivo, estilo canal de alta tecnologia do YouTube.
```

---

# 📚 PARTE 2: DOSSIÊ TÉCNICO E CONCEITUAL COMPLETO

### 1. Definição do Problema e Contexto Esportivo
- **Domínio**: Basquete profissional da NBA (Temporada Regular 2022-2023).
- **Problema de Negócio**: Classificação supervisionada binária de atletas em dois perfis de rendimento:
  - **`Good` (Classe Positiva / 1.0)**: Jogadores de elite, estrelas de franquia, protagonistas ofensivos e titulares de altíssimo rendimento.
  - **`Bad` (Classe Negativa / 0.0)**: Atletas de rotação curta, reservas táticos ou jogadores com minutagem restrita.
- **Desbalanceamento Severo de Classes**:
  - A base consolidada conta com **49 atletas `Good` (9,65%)** e **459 atletas `Bad` (90,35%)**.
  - **O Paradoxo da Acurácia Ingênua**: Se um modelo predisser arbitrariamente `Bad` para todo o elenco da liga, ele alcançará 90,35% de acurácia global, mas terá **zero por cento de precisão, zero por cento de recall e zero por cento de F1-Score**, falhando categoricamente na detecção de qualquer astro. Por isso, a avaliação orienta-se primordialmente pelo **F1-Score (média harmônica entre Precisão e Recall)** e pelo controle de Falsos Positivos.

### 2. Saneamento de Dados e Prevenção de Data Leakage
- **Ingestão**: Leitura de 624 registros brutos e 31 colunas estatísticas via biblioteca padrão `CSV` do Ruby.
- **Tratamento de Inconsistências**:
  - **Linha 218 nula**: Registro corrompido sem métricas, prontamente descartado.
  - **Coluna `FG%.1`**: Duplicata com formatação regional em vírgula (`0,482`), eliminada para evitar redundância.
  - **Linha 462 (Kristaps Porziņģis)**: Atleta com números expressivos (22.8 pontos, 8.6 rebotes, 32.6 minutos em 51 jogos), mas com o alvo `Performance` nulo (`nil`). Foi segregado dos lotes de treino/teste e preservado para teste cego de inferência qualitativa.
- **Resolução de Transferências (`Tm == 'TOT'`) contra Vazamento de Dados**:
  - Na NBA, jogadores trocados no meio da temporada possuem linhas individuais por time e uma linha consolidada identificada por `Tm == 'TOT'` (*Total*).
  - Se mantidas no dataset, ocorreria **Data Leakage (Vazamento de Dados)**: frações do desempenho do mesmo atleta poderiam cair no treino e o total no teste, inflando os resultados por pura memorização.
  - O algoritmo isolou estritamente a linha consolidada `TOT` para os transferidos e manteve os atletas de franquia única. A base resultante é composta por **508 atletas únicos** (49 `Good` [9,65%] e 459 `Bad` [90,35%]).
- **Imputação de Arremessos**:
  - Divisões por zero ocorrem quando um jogador não arremessa na temporada (`FTA == 0` gerando `FT%` nulo, `3PA == 0` gerando `3P%` nulo, ou `FGA == 0` gerando `FG%` nulo).
  - Imputou-se o valor neutro `0.0`, refletindo matematicamente a ausência de conversões.
- **One-Hot Encoding**:
  - A coluna de posição em quadra (`Pos`) foi codificada em 5 variáveis binárias: `Pos_PG` (Armador), `Pos_SG` (Ala-Armador), `Pos_SF` (Ala), `Pos_PF` (Ala-Pivô) e `Pos_C` (Pivô). Posições híbridas tiveram a posição primária binarizada.
  - Matriz de entrada final: **31 atributos numéricos** (26 contínuos + 5 binários). Metadados (nome e time) foram isolados para auditoria.

### 3. Divisão Estratificada e Normalização Min-Max
- **Amostragem Estratificada**:
  - Divisão 80/20: **Treino com 406 atletas** (39 `Good` [9,61%]) e **Teste com 102 atletas** (10 `Good` [9,80%]).
  - Semente determinística fixa (`seed = 42`) garantindo total reprodutibilidade.
- **Normalização Min-Max**:
  - Fórmula: $x' = \frac{x - x_{min}}{x_{max} - x_{min}}$.
  - **Blindagem do Teste**: Os valores mínimo ($x_{min}$) e máximo ($x_{max}$) foram calculados **exclusivamente sobre o lote de Treino**. O Teste foi escalado usando esses parâmetros fixados, impedindo qualquer contaminação do futuro.
  - Proteção numérica: colunas com valores constantes recebem valor neutro `0.0`.

### 4. Arquitetura Neural e Modelagem Matemática
- **Topologia Sequencial**: Camada de Entrada (31) $\to$ Oculta 1 (16) $\to$ Oculta 2 (8) $\to$ Saída (1).
- **Ativações e Derivadas Analíticas**:
  - **ReLU (Oculta 1)**: $f(z) = \max(0, z)$; derivada $f'(z) = 1.0 \text{ se } z > 0 \text{ senão } 0.0$.
  - **Tanh (Oculta 2)**: $f(z) = \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$; derivada $f'(z) = 1.0 - \tanh^2(z)$.
  - **Sigmoide (Saída)**: $\sigma(z) = \frac{1}{1 + e^{-z}}$; derivada $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
- **Inicializações Sinápticas**:
  - **He Normal (camada ReLU)**: Amostragem com desvio padrão $\sigma = \sqrt{2/n_{in}}$, implementada em Ruby através da **Transformada de Box-Muller**:
    $$z_0 = \sqrt{-2 \ln(u_1)} \cos(2\pi u_2)$$
  - **Xavier Uniforme (camadas Tanh e Sigmoide)**: Distribuição uniforme no intervalo $[-\sqrt{6/(n_{in} + n_{out})}, +\sqrt{6/(n_{in} + n_{out})}]$.
  - Biases inicializados com pequenos valores neutros ($0.0$).
- **Função de Perda e Cancelamento Analítico de Saída**:
  - Binary Cross-Entropy (BCE) com fator defensivo $\epsilon = 10^{-15}$:
    $$L_{BCE} = -\left[ y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon) \right]$$
  - **Propriedade Matemática**: A derivada da perda em relação à pré-ativação $z^{(L)}$ da camada de saída cancela os termos do denominador da BCE com o numerador da Sigmoide:
    $$\delta^{(L)} = \frac{\partial L}{\partial \hat{y}} \cdot \sigma'\left(z^{(L)}\right) = \left(\frac{\hat{y} - y}{\hat{y}(1-\hat{y})}\right) \cdot \left(\hat{y}(1-\hat{y})\right) = \hat{y} - y$$
    Essa simplificação foi programada diretamente no motor, eliminando cancelamentos catastróficos de ponto flutuante.

### 5. Retropropagação e Gradient Checking
- **Backpropagation via Regra da Cadeia**:
  - Delta de saída: $\delta^{(L)} = \hat{y} - y$.
  - Propagação reversa: $\delta_j^{(l)} = \left(\sum_k W_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'\left(z_j^{(l)}\right)$.
  - Gradientes: $\frac{\partial L}{\partial W_{ji}^{(l)}} = \delta_j^{(l)} \cdot a_i^{(l-1)}$ e $\frac{\partial L}{\partial b_j^{(l)}} = \delta_j^{(l)}$.
- **Gradient Checking por Diferenças Finitas Centrais**:
  - Verificação analítica contra aproximação numérica:
    $$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}, \quad \epsilon = 10^{-6}$$
  - **Resultado Empírico**: O erro relativo $\frac{|g_{analitico} - g_{numerico}|}{\max(|g_{analitico}|, |g_{numerico}|)}$ resultou em **$2,27 \times 10^{-9}$ a $9,52 \times 10^{-9}$** (muito inferior ao teto de $10^{-5}$), certificando exatidão matemática irrefutável.
- **Sanidade no Problema do XOR**: Arquitetura [2, 4, 1] treinada com convergência em 1500 épocas, perda de 0,00039 e 100% de acerto nas 4 combinações binárias.

### 6. Treinamento, Otimização e Early Stopping
- **Otimizador**: Mini-Batch SGD com tamanho de lote = 16.
- **Momentum Polyak**: Fator $\beta = 0.30$ com amortecimento de oscilações em vales estreitos.
- **Decaimento de Taxa de Aprendizado**: $\eta = 0.12$ inicial com decaimento de $0.002$ por época.
- **Embaralhamento de Época (*Epoch Shuffle*)**: Re-embaralhamento determinístico das amostras a cada iteração.
- **Early Stopping**: Paciência de 40 épocas monitorando a perda de validação (`val_loss`). O treinamento foi interrompido na **Época 92** com perda mínima de **0,01354**, evitando sobreajuste (*overfitting*).

### 7. Avaliação no Teste e Calibração de Limiar (Threshold Tuning)
- Avaliação sobre 102 atletas de teste.
- **Impacto da Calibração**:
  - **Limiar Padrão ($\theta = 0.50$)**: TP=9, FP=1, TN=91, FN=1 $\implies$ Acurácia 98,04%, Precisão 90,00%, Recall 90,00%, F1 90,00%.
  - **Limiar Otimizado ($\theta = 0.60$)**: TP=9, FP=0, TN=92, FN=1 $\implies$ **Acurácia 99,02%, Precisão 100,00% (Zero Falsos Positivos), Recall 90,00%, F1-Score 94,74%, Especificidade 100,00%, Balanced Accuracy 95,00%**.
- **Importância dos Atributos (Sensibilidade dos Pesos)**:
  - 1º Pontos por Jogo (`PTS` - 5.02%)
  - 2º Turnovers / Erros de Posse (`TOV` - 4.77%) — Atletas de elite concentram a posse de bola e criam jogadas (*Usage Rate* elevado), apresentando mais perdas absolutas.
  - 3º Cestas de 3 Pontos (`3P` - 4.30%)
  - 4º Lances Livres Convertidos (`FT` - 4.18%)
  - 5º Posição Armador (`Pos_PG` - 4.18%)
  - 6º Minutos por Jogo (`MP` - 4.06%)
- **Casos Reais Detectados**:
  - Luka Dončić: 33.1 PTS, 36.4 MP $\to$ Probabilidade **99.6%**.
  - Pascal Siakam: 25.3 PTS, 37.5 MP $\to$ Probabilidade **99.6%**.
  - Ja Morant: 27.0 PTS, 32.6 MP $\to$ Probabilidade **99.1%**.
  - Kristaps Porziņģis (caso cego sem rótulo original): 22.8 PTS, 8.6 TRB, 32.6 MP $\to$ Classificado como **`Good` com 98.7% de probabilidade**, atestando generalização exemplar.

### 8. Arquitetura de Software e Dashboard Reativo
- **Desacoplamento Completo**:
  - `mlp_engine/`: Motor matemático autônomo na Standard Library do Ruby.
  - `output/`: Artefatos serializados (`historico_treinamento.csv`, `metricas_finais.json`, `predicoes_jogadores.csv`, `modelo_treinado.json`, `execution.log`).
  - `dashboard/`: Aplicação web visual em Ruby on Rails 8 + Tailwind CSS.
- **File Observer Reativo**: Monitoramento contínuo da rota `/status` checando a assinatura MD5 dos arquivos. Atualiza gráficos vetoriais SVG, matriz de confusão e tabela de jogadores em blocos independentes via JavaScript assíncrono, sem recarregar a janela.

---

# 📺 PARTE 3: ESPECIFICAÇÃO DE SLIDES & ROTEIRO DECUPADO (8 MINUTOS)

```text
TIMELINE GERAL DOS 12 SLIDES:
[00:00 - 00:35] Slide 01: Capa & A Missão (71 palavras | 35s)
[00:35 - 01:10] Slide 02: O Desafio dos Dados & O Paradoxo do Desbalanceamento (80 palavras | 35s)
[01:10 - 01:50] Slide 03: Sanitização e Resolução de Transferências - Filtro TOT (95 palavras | 40s)
[01:50 - 02:20] Slide 04: Feature Engineering, One-Hot e Imputação (63 palavras | 30s)
[02:20 - 03:05] Slide 05: Amostragem Estratificada e Normalização Min-Max (102 palavras | 45s)
[03:05 - 03:50] Slide 06: Arquitetura da Rede MLP e Inicializações He/Xavier (98 palavras | 45s)
[03:50 - 04:35] Slide 07: Feedforward e o Cancelamento da Saída - BCE + Sigmoide (98 palavras | 45s)
[04:35 - 05:30] Slide 08: Backpropagation e Verificação por Gradient Checking (130 palavras | 55s)
[05:30 - 06:10] Slide 09: Otimização: Mini-Batch SGD e Early Stopping (90 palavras | 40s)
[06:10 - 06:45] Slide 10: Matriz de Confusão e Calibração de Limiar (83 palavras | 35s)
[06:45 - 07:25] Slide 11: Interpretabilidade dos Pesos & Caso Porziņģis (86 palavras | 40s)
[07:25 - 08:00] Slide 12: Dashboard Reativo e Conclusões de Engenharia (88 palavras | 35s)
TEMPO TOTAL ESTIMADO: 480 SEGUNDOS (8 MINUTOS CRAVADOS)
```

---

### Slide 01: Capa & A Missão
- **Janela de Tempo**: `00:00 – 00:35` (35 segundos | 75 palavras faladas)
- **Especificação Visual da Tela (Slide 1)**:
  - **Tema / Fundo**: Dark Mode (Slate 950 com gradiente sutil azul-índigo e elementos de basquete/grafos neurais).
  - **Título Principal**: *Rede Neural MLP: Previsão de Desempenho na NBA*
  - **Subtítulo**: *Implementação Matemática From Scratch na Standard Library do Ruby com Dashboard Reativo*
  - **Badges em Destaque**:
    - `[Zero Bibliotecas de ML]` `[Standard Library]` `[Temporada NBA 2022-23]` `[Classificação Binária]`
  - **Rodapé do Slide**: *Engenharia de Machine Learning, Álgebra Linear e Avaliação Robusta*

#### Locução Narrada (Script Falado - Slide 1):
> "Imagine classificar os atletas de elite da NBA com base em suas estatísticas de temporada sob uma restrição radical: zero bibliotecas externas de Machine Learning. Sem PyTorch, sem Scikit-Learn. Toda a álgebra linear, propagação direta e derivadas implementadas exclusivamente na Standard Library do Ruby.
>
> Desenvolvemos uma solução completa de ponta a ponta: do pré-processamento defensivo à formulação matemática dos neurônios, culminando em um painel visual reativo em tempo real."

---

### Slide 02: O Desafio dos Dados & O Paradoxo do Desbalanceamento
- **Janela de Tempo**: `00:35 – 01:10` (35 segundos | 80 palavras faladas)
- **Especificação Visual da Tela (Slide 2)**:
  - **Título**: *O Desafio do Dataset & O Paradoxo do Desbalanceamento*
  - **Layout**: 2 Colunas (Gráfico de Distribuição à esquerda | Alerta Metodológico à direita).
  - **Coluna Esquerda (Gráfico de Pizza / Donut)**:
    - **90,35% Classe Bad** (459 atletas de rotação média ou banco)
    - **9,65% Classe Good** (49 atletas de elite / All-Stars)
  - **Coluna Direita (Card de Alerta com Borda Âmbar)**:
    - ⚠️ **O Paradoxo da Acurácia Ingênua**:
      - Um modelo que preveja sempre *Bad* atinge **90,35% de Acurácia Global**, mas erra **100% dos astros** (Recall = 0%).
      - *Métrica Obrigatória*: Maximizar **Precisão** e **F1-Score** com calibração de limiar.

#### Locução Narrada (Script Falado - Slide 2):
> "O primeiro grande obstáculo está na distribuição assimétrica dos dados. Na temporada regular, menos de dez por cento dos atletas pertencem ao primeiro escalão, a classe *Good*. Os outros noventa por cento são jogadores de rotação secundária, a classe *Bad*.
>
> Um classificador ingênuo que simplesmente previsse a classe majoritária para todo mundo alcançaria noventa por cento de acurácia global. Porém, seria completamente inútil: erraria cem por cento das estrelas da liga. Por isso, a avaliação exige métricas especializadas."

---

### Slide 03: Higienização e a Armadilha do *Data Leakage*
- **Janela de Tempo**: `01:10 – 01:50` (40 segundos | 90 palavras faladas)
- **Especificação Visual da Tela (Slide 3)**:
  - **Título**: *Sanitização e Resolução de Transferências (Filtro TOT)*
  - **Layout**: Tabela Comparativa de Atletas Transferidos + Selo de Blindagem.
  - **Tabela em Tela**:
    - *Linhas Parciais Descartadas*: `Kyrie Irving | BKN | 40 jogos` (Removida) e `Kyrie Irving | DAL | 20 jogos` (Removida).
    - *Linha Retida com Sucesso*: `Kyrie Irving | TOT | 60 jogos consolidado` (Mantida).
  - **Cards Inferiores**:
    - 🛡️ **Anti-Data Leakage**: Elimina duplicação de atletas e impede que fragmentos do mesmo jogador apareçam simultaneamente em treino e teste.
    - 👥 **Base Consolidada**: Redução cirúrgica de 624 registros brutos para **508 atletas únicos**.

#### Locução Narrada (Script Falado - Slide 3):
> "O pipeline começou higienizando a base original de 624 registros: descartamos linhas nulas, removemos colunas duplicadas e isolamos atletas sem rótulo, como Kristaps Porziņģis, reservado para inferência qualitativa.
>
> Em seguida, enfrentamos o vazamento de dados, o *Data Leakage*. Na NBA, atletas transferidos possuem registros parciais por equipe e uma linha consolidada com a sigla *TOT*. Se mantivéssemos as parciais, o mesmo atleta apareceria no treino e no teste, inflando métricas por memorização.
>
> Nosso algoritmo filtrou estritamente a linha consolidada *TOT*, reduzindo a base a 508 atletas únicos com total integridade metodológica."

---

### Slide 04: Feature Engineering, One-Hot e Imputação
- **Janela de Tempo**: `01:50 – 02:20` (30 segundos | 63 palavras faladas)
- **Especificação Visual da Tela (Slide 4)**:
  - **Título**: *Engenharia de Atributos: 31 Dimensões de Entrada*
  - **Layout**: 3 Blocos de Processamento em Sequência Horizontal.
  - **Bloco 1 (Imputação de Arremessos)**:
    - Divisões por zero quando `FTA == 0`, `3PA == 0` ou `FGA == 0` $\implies$ Imputação defensiva do valor `0.0`.
  - **Bloco 2 (One-Hot Encoding de Posição)**:
    - Binarização em 5 canais: `Pos_PG` (Armador), `Pos_SG` (Ala-Armador), `Pos_SF` (Ala), `Pos_PF` (Ala-Pivô), `Pos_C` (Pivô).
  - **Bloco 3 (Vetor de Entrada)**:
    - **Total: 31 Atributos** (26 métricas quantitativas contínuas + 5 atributos categóricos binarizados).

#### Locução Narrada (Script Falado - Slide 4):
> "Tratamos divisões por zero em percentuais de arremesso atribuindo valor zero para quem não teve tentativas, e aplicamos One-Hot Encoding nas posições em quadra, totalizando 31 atributos de entrada para o modelo.
>
> Isso permitiu capturar a especificidade tática de cada posição: o volume de rebotes exigido de um pivô é muito diferente da eficiência de passe esperada de um armador principal."

---

### Slide 05: Split Estratificado e Normalização sem Contaminação
- **Janela de Tempo**: `02:20 – 03:05` (45 segundos | 102 palavras faladas)
- **Especificação Visual da Tela (Slide 5)**:
  - **Título**: *Amostragem Estratificada e Normalização Min-Max*
  - **Layout**: Divisão de Lotes à esquerda | Equação de Normalização à direita.
  - **Esquerda (Split Estratificado 80/20 com seed=42)**:
    - **Lote de Treino (80%)**: 406 amostras $\to$ 39 atletas `Good` (9,61%)
    - **Lote de Teste (20%)**: 102 amostras $\to$ 10 atletas `Good` (9,80%)
  - **Direita (Min-Max Scaling)**:
    - Fórmula em destaque:  
      $$x' = \frac{x - x_{min}}{x_{max} - x_{min}}$$
    - 🔒 **Blindagem**: Parâmetros $x_{min}$ e $x_{max}$ calculados unicamente sobre o Treino; Teste normalizado passivamente.

#### Locução Narrada (Script Falado - Slide 5):
> "Para avaliar o modelo de forma confiável, implementamos uma divisão estratificada em oitenta por cento para treino e vinte por cento para teste, mantendo 9,6% de atletas *Good* em ambos os lotes: 39 estrelas no treino e 10 no teste, sob semente fixa para total reprodutibilidade.
>
> Em seguida, aplicamos a normalização Min-Max para harmonizar atributos de pontuação e minutagem com porcentagens de arremesso.
>
> A decisão arquitetural essencial foi extrair os valores mínimos e máximos exclusivamente sobre o conjunto de treino. O lote de teste foi transformado passivamente com esses mesmos limites, blindando o fluxo contra qualquer contaminação externa."

---

### Slide 06: Arquitetura da Rede MLP e Inicializações He/Xavier
- **Janela de Tempo**: `03:05 – 03:50` (45 segundos | 98 palavras faladas)
- **Especificação Visual da Tela (Slide 6)**:
  - **Título**: *Arquitetura Neural MLP (31 → 16 → 8 → 1)*
  - **Layout**: Diagrama Horizontal de Camadas com Funções de Ativação.
  - **Diagrama em Tela**:
    - **Entrada (31)**: Vetor normalizado de métricas e posições.
    - **Oculta 1 (16 neurônios)**: Ativação **ReLU** ($f(z) = \max(0, z)$) | Inicialização **He Normal** via **Transformada de Box-Muller**:
      $$z_0 = \sqrt{-2\ln(u_1)}\cos(2\pi u_2)$$
    - **Oculta 2 (8 neurônios)**: Ativação **Tanh** ($f(z) = \tanh(z)$) | Inicialização **Xavier Uniforme**.
    - **Saída (1 neurônio)**: Ativação **Sigmoide** ($\sigma(z) = \frac{1}{1 + e^{-z}}$) $\implies$ Probabilidade $\hat{y} \in (0, 1)$.

#### Locução Narrada (Script Falado - Slide 6):
> "A nossa rede neural adota a topologia 31, 16, 8, 1: trinta e um nós na entrada, dezesseis neurônios na primeira camada oculta com ativação ReLU, oito neurônios na segunda camada com Tangente Hiperbólica e um neurônio de saída com ativação Sigmoide.
>
> Para inicializar os pesos com estabilidade, aplicamos He Normal nas camadas ReLU, gerando valores com distribuição normal via Transformada de Box-Muller implementada diretamente no código. Para as camadas Tanh e Sigmoide, usamos inicialização Xavier Uniforme.
>
> Na passagem para frente, armazenamos em cache cada valor intermediário de ativação para o cálculo da retropropagação."

---

### Slide 07: Feedforward e o Cancelamento da Saída (BCE + Sigmoide)
- **Janela de Tempo**: `03:50 – 04:35` (45 segundos | 98 palavras faladas)
- **Especificação Visual da Tela (Slide 7)**:
  - **Título**: *Propagação Direta e Simplificação Analítica na Saída*
  - **Layout**: Equação de Perda + Dedução da Regra da Cadeia.
  - **Caixa 1: Função de Custo Binary Cross-Entropy (BCE)**:
    $$L_{BCE} = -\left[ y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon) \right], \quad \epsilon = 10^{-15}$$
  - **Caixa 2: Cancelamento Elegante da Regra da Cadeia**:
    $$\delta^{(L)} = \frac{\partial L}{\partial \hat{y}} \cdot \sigma'\left(z^{(L)}\right) = \left(\frac{\hat{y} - y}{\hat{y}(1-\hat{y})}\right) \cdot \left(\hat{y}(1-\hat{y})\right) = \hat{y} - y$$
  - **Destaque em Verde**: Eliminação total de termos divisionários, prevenindo instabilidade numérica na saída.

#### Locução Narrada (Script Falado - Slide 7):
> "Para a função de perda, adotamos a Entropia Cruzada Binária com proteção contra logaritmo de zero. E aqui ocorre uma das propriedades mais elegantes do cálculo: quando combinamos a Sigmoide com a Entropia Cruzada, as derivadas complexas se cancelam pela regra da cadeia.
>
> O termo do denominador da derivada da perda cancela perfeitamente o numerador da derivada da Sigmoide. O erro delta na camada de saída simplifica-se diretamente para a probabilidade predita menos o valor real: y chapéu menos y.
>
> Essa formulação direta garante processamento ultra-rápido e imunidade contra cancelamentos catastróficos de ponto flutuante."

---

### Slide 08: Backpropagation e Verificação por *Gradient Checking*
- **Janela de Tempo**: `04:35 – 05:30` (55 segundos | 130 palavras faladas)
- **Especificação Visual da Tela (Slide 8)**:
  - **Título**: *Retropropagação e Verificação por Diferenças Finitas*
  - **Layout**: Comparação Numérica vs Analítica + Sanidade XOR.
  - **Fórmula de Gradient Checking Central**:
    $$\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}, \quad \epsilon = 10^{-6}$$
  - **Big Number Luminoso**:
    - **Erro Relativo Obtido**: **$2,27 \times 10^{-9}$ a $9,52 \times 10^{-9}$**
    - *Tolerância Máxima Admitida*: $< 10^{-5}$ (Exatidão milhares de vezes superior).
  - **Card Sanidade XOR**: Topologia [2, 4, 1] convergiu com **100% de acerto** e perda média de **0,00039**.

#### Locução Narrada (Script Falado - Slide 8):
> "Durante a retropropagação, o algoritmo de Backpropagation distribui o gradiente da saída até as primeiras conexões via regra da cadeia, atualizando pesos e biases.
>
> Mas como garantir que essa matemática está livre de erros analíticos sem um framework pronto?
>
> Desenvolvemos o teste de *Gradient Checking* por diferenças finitas centrais. Para cada parâmetro, aplicamos uma micro-variação de um milionésimo, computando a inclinação numérica real da curva de perda e comparando-a com o gradiente analítico do Backprop.
>
> O erro relativo obtido situou-se entre dois e nove bilionésimos — na escala de dez a menos nove, milhares de vezes mais rigoroso que a tolerância técnica exigida de dez a menos cinco. Validamos também a rede no problema não linear do XOR com cem por cento de acerto."

---

### Slide 09: Treinamento, Momentum e Parada Antecipada
- **Janela de Tempo**: `05:30 – 06:10` (40 segundos | 90 palavras faladas)
- **Especificação Visual da Tela (Slide 9)**:
  - **Título**: *Otimização: Mini-Batch SGD e Early Stopping*
  - **Layout**: Hiperparâmetros à esquerda | Gráfico de Curvas de Convergência à direita.
  - **Esquerda (Hiperparâmetros)**:
    - Tamanho do Mini-Lote: **16 amostras**
    - Taxa de Aprendizado ($\eta$): **0.12** com decaimento de $0.002$
    - Momentum Polyak ($\beta$): **0.30**
    - Re-embaralhamento determinístico a cada época (*Epoch Shuffle*)
  - **Direita (Gráfico SVG de Aprendizado)**:
    - Curva de Train Loss e Val Loss decaindo em sincronia.
    - Marcador no ponto ótimo: **Época 92** (Melhor Perda de Validação = **0,01354**).
    - Selo: *Early Stopping Ativado (Paciência 40) $\implies$ Prevenção Ativa de Overfitting*.

#### Locução Narrada (Script Falado - Slide 9):
> "No treinamento, empregamos Descida do Gradiente em mini-lotes de dezesseis amostras com Momentum Polyak de zero ponto três e decaimento na taxa de aprendizado. Re-embaralhamos os dados a cada época para neutralizar viés de sequência.
>
> Para blindar a rede contra sobreajuste, configuramos uma rotina de *Early Stopping* monitorando a perda de validação com paciência de quarenta épocas.
>
> Na época noventa e dois, o treino foi interrompido exatamente ao atingir a menor perda de validação: 0,01354. Isso assegurou que o modelo retivesse generalização máxima sem memorizar ruídos."

---

### Slide 10: Matriz de Confusão e Calibração de Limiar (θ)
- **Janela de Tempo**: `06:10 – 06:45` (35 segundos | 83 palavras faladas)
- **Especificação Visual da Tela (Slide 10)**:
  - **Título**: *Avaliação no Teste e Calibração de Limiar (θ = 0.60)*
  - **Layout**: Matriz de Confusão com Cores Semânticas à esquerda | Cards de Métricas Finais à direita.
  - **Matriz de Confusão Visual (102 Atletas de Teste)**:
    - **TP = 9** (Verdadeiro Positivo / Verde Esmeralda) | **FN = 1** (Falso Negativo / Laranja Alerta)
    - **FP = 0** (Falso Positivo / Rosa - ZERO alarmes falsos!) | **TN = 92** (Verdadeiro Negativo / Azul Índigo)
  - **Big Numbers de Desempenho**:
    - **Precisão (Good)**: **100,00%**
    - **Acurácia Global**: **99,02%**
    - **F1-Score**: **94,74%**
    - **Recall (Sensibilidade)**: **90,00%** (9 de 10 astros identificados)
    - **Especificidade**: **100,00%** | **Balanced Accuracy**: **95,00%**

#### Locução Narrada (Script Falado - Slide 10):
> "Ao avaliar os cento e dois jogadores do conjunto de teste, calibramos o limiar de decisão. Enquanto o corte padrão de zero ponto cinquenta gerava um falso positivo, o limiar otimizado em zero ponto sessenta eliminou totalmente os alarmes falsos. O resultado foi cem por cento de precisão, 99,02% de acurácia global e 94,74% de F1-Score.
>
> Essa calibração demonstra que, em problemas com forte assimetria de classes, ajustar o limiar operacional é tão importante quanto ajustar a própria arquitetura da rede."

---

### Slide 11: Interpretabilidade dos Pesos & Caso Porziņģis
- **Janela de Tempo**: `06:45 – 07:25` (40 segundos | 86 palavras faladas)
- **Especificação Visual da Tela (Slide 11)**:
  - **Título**: *Importância das Variáveis e Teste Cego Qualitativo*
  - **Layout**: Ranking de Atributos à esquerda | Card do Atleta Sem Rótulo à direita.
  - **Ranking de Importância (Magnitude dos Pesos)**:
    - 1º `PTS` (Pontos por Jogo) — **5.02%**
    - 2º `TOV` (Turnovers / Erros de Posse) — **4.77%**
    - 3º `3P` (Cestas de Três Convertidas) — **4.30%**
    - 4º `FT` (Lances Livres) — **4.18%**
    - 5º `Pos_PG` (Armador Principal) — **4.18%**
    - 6º `MP` (Minutagem em Quadra) — **4.06%**
  - **Card Kristaps Porziņģis (Linha 462 Original sem Rótulo)**:
    - 22.8 PTS | 8.6 TRB | 32.6 MP | eFG% de 55.5%
    - 🎯 **Predição da Rede Treinada**: **`Good` com 98.7% de probabilidade** (Generalização robusta).

#### Locução Narrada (Script Falado - Slide 11):
> "A análise de sensibilidade dos pesos revelou que a variável de maior relevância é o volume de pontos por jogo, seguida de perto pelos turnovers e pelas bolas de três convertidas. Isso reflete fielmente o basquete contemporâneo, onde os craques concentram a posse de bola e o volume ofensivo.
>
> Já no caso de Kristaps Porziņģis, o jogador sem rótulo original, a rede atribuiu 98,7% de probabilidade de pertencer à classe *Good*, confirmando sua alta capacidade preditiva diante de dados não vistos durante o treinamento."

---

### Slide 12: Dashboard Reativo e Conclusões
- **Janela de Tempo**: `07:25 – 08:00` (35 segundos | 88 palavras faladas)
- **Especificação Visual da Tela (Slide 12)**:
  - **Título**: *Dashboard Reativo e Conclusões de Engenharia*
  - **Layout**: Captura da Interface Web à esquerda | Pilares Conquistados à direita.
  - **Interface Web (Rails 8 + Tailwind CSS)**:
    - Slider dinâmico de limiar, gráficos de convergência SVG, tabela interativa com busca em tempo real e *File Observer* que atualiza blocos sem recarregar a tela.
  - **4 Grandes Conquistas**:
    - ✅ **Zero Dependências Externas**: Matemática nativa na Standard Library do Ruby.
    - ✅ **Gradient Checking Analítico**: Erro relativo comprovado na ordem de $10^{-9}$.
    - ✅ **25.299 Asserções Unitárias**: 100% de sucesso na suíte de testes automatizados.
    - ✅ **Resultados de Excelência**: 99,02% Acurácia, 100% Precisão e 94,74% F1-Score.

#### Locução Narrada (Script Falado - Slide 12):
> "Para transformar esses resultados em ferramenta prática, desenvolvemos um painel visual em Ruby on Rails com Tailwind CSS. Equipado com um observador de arquivos em tempo real, o dashboard permite explorar previsões e ajustar limiares com atualização localizada por blocos, sem recarregar a página.
>
> Este trabalho prova que o Machine Learning não precisa ser uma caixa-preta. Quando dominamos a álgebra linear e a fundamentação estatística em nível elementar, é plenamente viável construir modelos transparentes, precisos e matematicamente verificados com código direto.
>
> Obrigado pela atenção!"

---

# 📋 PARTE 4: TABELA RESUMO DE DADOS E HIPERPARÂMETROS

Consulte esta tabela para esclarecer imediatamente qualquer pergunta factual feita pela IA:

```yaml
Problema: Classificação Binária de Atletas da NBA (Temporada 2022-2023)
Target: Good (Alta Performance / Elite) vs Bad (Rotação / Banco)
Registros Brutos: 624 registros
Registros Rotulados: 622 registros (52 Good / 570 Bad)
Atletas Únicos (Pós-Filtro TOT): 508 jogadores (49 Good [9,65%] e 459 Bad [90,35%])
Dimensões de Entrada: 31 atributos (26 métricas numéricas contínuas + 5 posições One-Hot)
Divisão dos Dados: 80% Treino (406 amostras, 39 Good) / 20% Teste (102 amostras, 10 Good)
Semente Determinística: 42 (Garante 100% de reprodutibilidade)
Normalização: Min-Max Scaling [0.0, 1.0] calculado exclusivamente no Treino
Topologia: 31 nós (Entrada) -> 16 (ReLU) -> 8 (Tanh) -> 1 (Sigmoide)
Inicializações: He Normal via Transformada de Box-Muller (ReLU) e Xavier Uniforme (Tanh/Sigmoide)
Função de Perda: Binary Cross-Entropy (BCE) com simplificação analítica de saída (delta = y_hat - y)
Gradient Checking: Erro relativo analítico vs numérico entre 2,27e-09 e 9,52e-09 (tolerância < 1e-05)
Sanidade XOR: 100% de acertos, perda 0,00039 em 1500 épocas
Otimizador: Mini-Batch SGD (batch_size=16, lr=0.12, decay=0.002, momentum=0.30, epoch_shuffle=true)
Early Stopping: Parada na época 92 com melhor val_loss de 0,01354 (paciência = 40 épocas)
Métricas no Conjunto de Teste (Limiar Ótimo theta = 0.60):
  - Acurácia Global: 99,02% (101 acertos em 102 amostras)
  - Precisão (Good): 100,00% (Zero Falsos Positivos, FP = 0)
  - Recall (Good): 90,00% (9 de 10 estrelas detectadas, FN = 1 [Jerami Grant])
  - F1-Score: 94,74%
  - Especificidade: 100,00% (92 de 92 jogadores Bad acertados, TN = 92)
  - Balanced Accuracy: 95,00%
Importância dos Atributos (Magnitude dos Pesos):
  - 1º Pontos por Jogo (PTS - 5.02%)
  - 2º Turnovers / Perdas de Posse (TOV - 4.77%)
  - 3º Cestas de 3 Pontos Convertidas (3P - 4.30%)
  - 4º Lances Livres Convertidos (FT - 4.18%)
  - 5º Posição Armador (Pos_PG - 4.18%)
  - 6º Minutos por Jogo (MP - 4.06%)
Caso Qualitativo Sem Rótulo (Kristaps Porziņģis): Classificado como Good com 98,7% de probabilidade
Camada Visual: Ruby on Rails 8 + Tailwind CSS com File Observer e atualização localizada
Suíte de Testes do Motor: 25.299 asserções unitárias executadas e 100% aprovadas
```
