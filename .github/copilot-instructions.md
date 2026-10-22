# GitHub Copilot Instructions — Rede Neural MLP (Ruby Puro)

Este arquivo define o contexto e as regras para o GitHub Copilot e assistentes integrados no VS Code.

## Contexto do Projeto
- **Linguagem**: Ruby puro (Standard Library apenas). Sem Ruby on Rails.
- **Objetivo**: Implementação manual de uma Rede Neural Multi-Layer Perceptron (MLP) para classificar o desempenho de atletas da NBA a partir de estatísticas de jogo (`dataset.csv`).
- **Restrição Primária**: Proibido o uso de bibliotecas/gems de Machine Learning prontas (ex: `scikit-learn`, `torch-rb`, `tensorflow`, `rumale`).

## Recomendações de Código
1. Toda lógica de rede neural (Forward, Backpropagation, Gradient Descent, Cálculo de Perda) deve ser implementada em Ruby puro.
2. Toda métrica de avaliação (Matriz de confusão, Acurácia, Precisão, Recall, F1) deve ser calculada manualmente.
3. Prevenir vazamento de dados: para jogadores transferidos, utilizar apenas as linhas onde `Tm == 'TOT'`.
4. Tratar o desbalanceamento de classes (~8.3% Good vs ~91.7% Bad) utilizando divisão estratificada e priorizando métricas como Recall e F1-Score em vez de apenas acurácia.
5. Manter código limpo e modular dentro da pasta `lib/`.
