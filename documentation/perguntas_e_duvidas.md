# ❓ Perguntas e Dúvidas Técnicas do Projeto — Rede Neural MLP em Ruby Puro

Este documento reúne todas as dúvidas, decisões de modelagem e definições de entrega para alinhamento com a equipe e com os requisitos do professor.

Você pode responder diretamente no chat ou preencher as respostas neste próprio arquivo!

---

## 🏀 1. Tratamento e Integridade do Dataset da NBA

### Pergunta 1.1: O que fazer com o jogador Kristaps Porziņģis (Linha 462)?
- **Contexto**: Na linha 462 do `dataset.csv`, Kristaps Porziņģis possui números expressivos de titular e destaque (PTS: 22.8, TRB: 8.6, BLK: 1.5, MP: 32.6), condizentes com os outros 52 jogadores classificados como `Good`. Porém, o campo `Performance` está nulo (`nil`). Na especificação acadêmica consta: *"Good (52) / Bad (570)"*, totalizando 622 instâncias rotuladas.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Descartar a linha 462 do conjunto de classificação para manter estritamente a contagem oficial de 52 `Good` e 570 `Bad` estipulada pelo professor no enunciado.
  - [ ] **Opção B**: Imputar manualmente como `Good` justificando no relatório que o atleta possui métricas de All-Star e que se tratou de uma falha de preenchimento na base original.
  - [ ] **Opção C**: Utilizar o atleta como um caso de validação "às cegas" (inferência de teste qualitativa sem rótulo prévio para ver se o modelo prevê `Good`).
- **Sua Resposta / Comentário**:

---

### Pergunta 1.2: Qual regra adotar para os 57 jogadores transferidos (`Tm == 'TOT'`)?
- **Contexto**: Atletas trocados de equipe durante a temporada possuem uma linha com `Tm == 'TOT'` (estatísticas acumuladas da temporada inteira) e linhas individuais por equipe (ex: *Nickeil Alexander-Walker* tem 3 linhas: TOT, UTA e MIN). Se mantivermos todas as linhas, o mesmo jogador pode cair tanto em treino quanto em teste, gerando **vazamento de dados (data leakage)**.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Filtrar e manter **apenas a linha `TOT`** para jogadores transferidos (e descartar as linhas parciais por franquia). Jogadores que atuaram em um único time mantêm sua linha normal. Dessa forma, cada atleta é único na base (~539 atletas no total).
  - [ ] **Opção B**: Manter as 622 instâncias originais sem descarte de linhas, mas garantir que todas as linhas do mesmo atleta fiquem obrigatoriamente no mesmo conjunto (ou todas em treino, ou todas em teste).
- **Sua Resposta / Comentário**:

---

### Pergunta 1.3: Quais colunas devem entrar como características (features) da rede?
- **Contexto**: O dataset possui 31 colunas. Algumas são identificadores textuais (`Player`, `Tm`), outras são redundantes (`FG%.1` em formato de vírgula brasileira), outras são categóricas (`Pos`) e as demais são estatísticas numéricas de jogo.
- **Proposta Recomendada**:
  - **Excluir do treino**: `Player` (nome não é estatística generalizável), `Tm` (franquia) e `FG%.1` (duplicata).
  - **Transformar**: `Pos` convertida para One-Hot Encoding (5 variáveis binárias: `Pos_PG`, `Pos_SG`, `Pos_SF`, `Pos_PF`, `Pos_C`).
  - **Manter como features numéricas**: As ~23 estatísticas de jogo (`Age`, `G`, `GS`, `MP`, `FG`, `FGA`, `FG%`, `3P`, `3PA`, `3P%`, `2P`, `2PA`, `2P%`, `eFG%`, `FT`, `FTA`, `FT%`, `ORB`, `DRB`, `TRB`, `AST`, `STL`, `BLK`, `TOV`, `PF`, `PTS`).
- **Pergunta**: Concorda com essa seleção de features ou prefere selecionar um subconjunto mais enxuto focado apenas nas estatísticas principais?
- **Sua Resposta / Comentário**:

---

## 🧠 2. Modelagem Matemática e Hiperparâmetros da MLP

### Pergunta 2.1: Função de Custo — Binary Cross-Entropy (BCE) ou Erro Quadrático Médio (MSE)?
- **Contexto**: Para problemas de classificação binária com saída sigmoidal, a literatura recomenda **Binary Cross-Entropy (BCE)**, pois evita a lentidão de aprendizado causada pela saturação da sigmoide e simplifica a derivada para $(\hat{y} - y)$. Contudo, muitos cursos introdutórios abordam primeiro o **MSE**.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Implementar ambas na biblioteca em Ruby (`BCE` e `MSE`), permitindo alternar por parâmetro, e demonstrar no relatório a comparação empírica entre as duas.
  - [ ] **Opção B**: Adotar exclusivamente Binary Cross-Entropy (BCE).
  - [ ] **Opção C**: Adotar exclusivamente Erro Quadrático Médio (MSE).
- **Sua Resposta / Comentário**:

---

### Pergunta 2.2: Função de Ativação das Camadas Ocultas
- **Contexto**: O enunciado cita a função sigmoidal como exemplo. Em redes multicamadas, funções como **ReLU** costumam convergir mais rapidamente e evitam o problema de desvanecimento do gradiente, enquanto a **Sigmoide** é o clássico acadêmico.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Suportar tanto `Sigmoid` quanto `ReLU` na camada oculta (mantendo sempre `Sigmoid` no neurônio de saída para probabilidade entre 0 e 1), comparando os resultados na grade de experimentos.
  - [ ] **Opção B**: Usar exclusivamente `Sigmoid` em todas as camadas conforme o exemplo tradicional do professor.
- **Sua Resposta / Comentário**:

---

### Pergunta 2.3: Calibração de Limiar de Decisão (Threshold Tuning)
- **Contexto**: Como a classe positiva `Good` representa apenas ~8,3% do dataset, o limiar padrão de probabilidade de $0.5$ pode gerar muitos Falsos Negativos (o modelo pode ficar tímido para apontar um jogador como `Good`).
- **Pergunta**: Deseja que o modelo encontre e sugira automaticamente o **limiar ótimo** (aquele que maximiza o F1-Score ou equilibra Precisão e Recall) além de apresentar o resultado no limiar padrão de 0.5?
- **Sua Resposta / Comentário**:

---

## 📊 3. Visualizações e Interface de Usuário

### Pergunta 3.1: Formato dos Gráficos e Visualizações
- **Contexto**: A foto do quadro em sala de aula permite o uso de bibliotecas para gerar gráficos e matriz de confusão (como `matplotlib` em Python). Como estamos desenvolvendo em **Ruby puro sem gems pesadas**, temos algumas alternativas elegantes.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Implementar visualizações textuais ricas em formato ASCII no terminal (curva de perda e tabela da matriz de confusão) **E** gerar um arquivo HTML leve independente com gráficos vetoriais em SVG (abrível em qualquer navegador para apresentação).
  - [ ] **Opção B**: Apenas saída formatada no terminal (ASCII / tabelas).
  - [ ] **Opção C**: Exportar os históricos em CSV para plotar externamente caso necessário.
- **Sua Resposta / Comentário**:

---

## 🎓 4. Entrega Acadêmica e Organização

### Pergunta 4.1: Quem são os integrantes do grupo?
- **Contexto**: O trabalho pode ser feito em grupos de até 3 participantes e requer a entrega de um relatório e apresentação oral.
- **Nomes e Matrículas dos Integrantes** (para incluirmos no cabeçalho do código, documentação e relatório):
  1. *Integrante 1*:
  2. *Integrante 2*:
  3. *Integrante 3*:

---

### Pergunta 4.2: Formato preferido para o Relatório Descritivo Final
- **Contexto**: O enunciado exige a entrega de um relatório descritivo abordando os 5 itens: (1) Preparação dos dados, (2) Implementação do modelo, (3) Treinamento, (4) Avaliação e ajuste, (5) Interpretação e conclusão.
- **Opções**:
  - [ ] **Opção A (Recomendada)**: Documento completo e diagramado em Markdown em `documentation/relatorio_final.md` (fácil de converter para PDF ou copiar para Word/Google Docs).
  - [ ] **Opção B**: Além do Markdown, fornecer roteiro em tópicos pronto para apresentação de slides.
- **Sua Resposta / Comentário**:
