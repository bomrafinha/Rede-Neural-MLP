# GEMINI.md — Antigravity & Gemini Workspace Instructions

Este arquivo fornece diretrizes de contexto para o Google Antigravity e modelos da família Gemini operando no repositório `Rede-Neural-MLP`.

## Contexto Operacional
- **Projeto**: Rede Neural MLP — Previsão de Desempenho de Jogadores da NBA.
- **Integrantes**: Izabelle Machado Bof, João Pedro Corso de Oliveira, Rafael Rossa (UCS).
- **Linguagem e Ambientes**: Ruby 4.0.2 gerenciado via `rbenv` (`~/.rbenv/shims/ruby`) no Linux (Kubuntu 26.04, Fedora 44) e compatível com Windows 10/11.
- **Paradigma**: Ruby orientado a objetos, sem frameworks externos de Machine Learning.
- **Domínio**: Rede Neural Multi-Layer Perceptron (MLP) para classificação binária de atletas da NBA (`Good` vs `Bad`).
- **Estrutura de Pastas**:
  - `mlp_engine/`: Motor da rede neural em Ruby (`bin/`, `lib/`, `test/`).
  - `output/`: Pasta compartilhada na raiz com relatórios em CSV e JSON.
  - `dashboard/`: Aplicação visual independente em Ruby on Rails + TailwindCSS (local).
- **Visualização**: Exportação em CSV dos dados de treino em `output/`; interface gráfica separada em pasta dedicada após 100% da parte funcional concluída.

## Regras de Comportamento para o Agente
1. **Zero External ML Dependencies**:
   - Nunca sugira nem instale gems de aprendizado de máquina (`torch-rb`, `tensorflow`, `rumale`, etc.).
   - Toda álgebra linear, funções de ativação, backpropagation e métricas devem ser implementadas usando arrays e matemática padrão em Ruby.
2. **Qualidade e Estilo Ruby**:
   - Siga as convenções do Ruby Style Guide.
   - Use snake_case para métodos e variáveis, CamelCase para classes e módulos.
   - Escreva código legível, documentado e com tipagem conceitual clara através de testes unitários ou asserções.
3. **Gerenciamento de Contexto e Skills**:
   - Utilize as skills em `.agents/skills/` (`nba-data-pipeline`, `mlp-ruby-engine`, `model-evaluation-metrics`) ao propor ou implementar componentes correspondentes.
4. **Respeito aos Dados**:
   - Sempre respeite as regras de divisão estratificada e prevenção de vazamento de dados (`Tm == 'TOT'`).
5. **Rigor e Corretude Matemática**:
   - Desenvolva com assertividade matemática cirúrgica, programação defensiva (`safe_exp`, `safe_log`, `assert_finite!`), controle total de sementes (`seed`) e validação de gradientes via *Gradient Checking*.
6. **Código Didático e Autodescritivo**:
   - Documente fartamente classes e métodos com explicações conceituais e fórmulas matemáticas para que pessoas sem vivência em Ruby entendam facilmente cada linha.
7. **Controle de Checklist**:
   - Atualize continuamente o arquivo [`documentation/checklist_tarefas_implementacao.md`](file:///home/rafael.rossa/Projetos/Rede-Neural-MLP/documentation/checklist_tarefas_implementacao.md) marcando cada micro-tarefa concluída (`- [x]`), preservando integralmente o histórico de tarefas (nunca deletar itens).
8. **Tratamento Robusto de Exceções e Logs de Execução**:
   - Modele erros com hierarquia customizada (`MLPEngine::Error`, `DataValidationError`, etc.) e utilize o `Logger` padrão do Ruby com níveis de severidade (`INFO`, `WARN`, `ERROR`, `FATAL`) para registrar o progresso operacional completo da execução e diagnóstico de falhas em `output/execution.log` e no console.
9. **Proibição Estrita de Jargões ("Ruby Puro", "Nível/Padrão NASA")**:
   - Nunca utilize expressões como "Ruby Puro", "Nível NASA" ou "Padrão NASA" nos códigos, comentários, logs, documentações, apresentações ou relatórios. Mantenha uma redação sóbria, técnica, objetiva e profissional.
