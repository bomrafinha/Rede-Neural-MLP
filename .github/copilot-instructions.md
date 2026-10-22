# GitHub Copilot Instructions — Rede Neural MLP (Ruby Puro)

Este arquivo define o contexto e as regras para o GitHub Copilot e assistentes integrados no VS Code.

## Contexto do Projeto
- **Autores**: Izabelle Machado Bof, João Pedro Corso de Oliveira, Rafael Rossa (UCS).
- **Linguagem**: Ruby puro (Standard Library apenas). Sem Ruby on Rails.
- **Ambientes**: Linux (Kubuntu 26.04, Fedora 44 com rbenv) e Windows 10/11.
- **Objetivo**: Implementação manual de uma Rede Neural Multi-Layer Perceptron (MLP) para classificar o desempenho de atletas da NBA a partir de estatísticas de jogo (`dataset.csv`).
- **Restrição Primária**: Proibido o uso de bibliotecas/gems de Machine Learning prontas (ex: `scikit-learn`, `torch-rb`, `tensorflow`, `rumale`).
- **Visualização**: Gravar históricos de perda e métricas em CSV; interface visual será feita em pasta dedicada após 100% da parte funcional concluída.

## Recomendações de Código
1. Toda lógica de rede neural (Forward, Backpropagation, Gradient Descent, Cálculo de Perda) deve ser implementada em Ruby puro.
2. Toda métrica de avaliação (Matriz de confusão, Acurácia, Precisão, Recall, F1) deve ser calculada manualmente.
3. Prevenir vazamento de dados: para jogadores transferidos, utilizar apenas as linhas onde `Tm == 'TOT'`.
4. Tratar o desbalanceamento de classes (~8.3% Good vs ~91.7% Bad) utilizando divisão estratificada e priorizando métricas como Recall e F1-Score em vez de apenas acurácia.
5. Manter código do motor limpo e modular dentro da subpasta `mlp_engine/` (`mlp_engine/lib/`, `mlp_engine/bin/`, `mlp_engine/test/`).
6. Gravar arquivos de exportação na pasta compartilhada `output/` na raiz do projeto.
7. Padrão de Confiabilidade "Nível NASA": máxima assertividade matemática, sementes fixas para reprodutibilidade, proteção contra overflow/underflow (`safe_exp`, `safe_log`) e verificação de gradientes por diferenças finitas.
8. Documentação Didática Completa: código ricamente documentado com docstrings explicando o "porquê", as fórmulas matemáticas e o fluxo passo a passo de modo acessível para quem não conhece Ruby.
9. Gestão de Checklist: marcar progressivamente `- [x]` no arquivo `documentation/checklist_tarefas_implementacao.md` sem nunca remover ou apagar itens.
10. Sistema de Logs de Execução e Exceções: Registrar todo o progresso operacional (carregamento de dados, evolução do treino, métricas) e erros/exceções com `Logger` no arquivo `output/execution.log` e console.
