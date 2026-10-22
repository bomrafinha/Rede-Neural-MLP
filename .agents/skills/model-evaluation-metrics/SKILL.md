---
name: model-evaluation-metrics
description: >-
  Use this skill when calculating confusion matrix, accuracy, precision, recall,
  F1-score, loss progression curves, and threshold tuning manually in pure Ruby.
---

# Model Evaluation Metrics Skill (Ruby Puro)

Este skill define a implementação e verificação de métricas de avaliação de desempenho para classificação binária sem o uso de bibliotecas prontas.

## 1. Matriz de Confusão

Compara o valor real ($y \in \{0, 1\}$) com a predição binária ($\hat{y}_{bin} \in \{0, 1\}$):
- Dado um limiar $\theta$ (default: 0.5): $\hat{y}_{bin} = \begin{cases} 1 & \text{se } \hat{y} \ge \theta \\ 0 & \text{se } \hat{y} < \theta \end{cases}$

| Real \ Previsto | Previsto Positivo (`Good` / 1) | Previsto Negativo (`Bad` / 0) |
| :--- | :--- | :--- |
| **Real Positivo (`Good` / 1)** | **Verdadeiro Positivo (TP)** | **Falso Negativo (FN)** |
| **Real Negativo (`Bad` / 0)** | **Falso Positivo (FP)** | **Verdadeiro Negativo (TN)** |

### Algoritmo em Ruby:
```ruby
tp = 0; fp = 0; tn = 0; fn = 0
predictions.zip(actuals).each do |pred, actual|
  pred_bin = pred >= threshold ? 1 : 0
  act_bin  = actual >= 0.5 ? 1 : 0

  if act_bin == 1 && pred_bin == 1 then tp += 1
  elsif act_bin == 0 && pred_bin == 1 then fp += 1
  elsif act_bin == 0 && pred_bin == 0 then tn += 1
  elsif act_bin == 1 && pred_bin == 0 then fn += 1
  end
end
```

## 2. Métricas de Classificação

Todas as fórmulas devem proteger contra divisão por zero:

1. **Acurácia (Accuracy)**:
   $$\text{Acurácia} = \frac{TP + TN}{TP + TN + FP + FN}$$
   *Cuidado*: Em classes desbalanceadas (ex: 91.7% negativos), a acurácia é distorcida.

2. **Precisão (Precision)**:
   $$\text{Precisão} = \frac{TP}{TP + FP}$$
   "Dos jogadores que o modelo classificou como Good, quantos realmente eram Good?"

3. **Revocação / Sensibilidade (Recall)**:
   $$\text{Recall} = \frac{TP}{TP + FN}$$
   "Dos jogadores que eram realmente Good, quantos o modelo conseguiu detectar?"

4. **F1-Score**:
   $$\text{F1} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$$
   Média harmônica entre Precisão e Recall. Ideal para datasets desbalanceados.

## 3. Calibração de Limiar (Threshold Tuning)

Dado o desbalanceamento (~8.3% positivos):
1. O limiar padrão de $0.5$ costuma gerar muitos Falsos Negativos ($FN$), pois a rede aprende a probabilidade a priori baixa da classe.
2. Varrer limiares de $0.10$ a $0.90$ com passo de $0.05$.
3. Para cada limiar, recalcular a Matriz de Confusão, Precisão, Recall e F1-Score.
4. Identificar o limiar ótimo que maximiza o F1-Score ou prioriza Recall aceitando uma margem controlada de Falsos Positivos.

## 4. Visualização e Relatório em Terminal

Exibir a matriz de confusão formatada no terminal com caracteres ASCII:
```text
==================================================
              MATRIZ DE CONFUSÃO (Threshold: 0.35)
==================================================
                 Previsto: Good      Previsto: Bad
  Real: Good        TP = 9              FN = 1
  Real: Bad         FP = 4              TN = 110
--------------------------------------------------
  Acurácia:  95.97%
  Precisão:  69.23%
  Recall:    90.00%
  F1-Score:  78.26%
==================================================
```
