---
name: mlp-ruby-engine
description: >-
  Use this skill when designing, implementing, training, or debugging the
  Multi-Layer Perceptron (MLP) architecture, forward pass, activation functions,
  loss computation, and backpropagation in pure Ruby.
---

# MLP Ruby Engine Skill

Este skill orienta a implementação e depuração do motor matemático de Rede Neural Perceptron Multicamadas (MLP) utilizando a biblioteca padrão do Ruby.

## 1. Arquitetura da Rede e Representação de Dados

A rede é composta por camadas sequenciais:
- Camada de Entrada: $n_{in}$ neurônios (correspondente ao número de features selecionadas, ex: ~25 atributos).
- Camadas Ocultas: 1 ou 2 camadas com $n_{hidden}$ neurônios (ex: [16] ou [16, 8]).
- Camada de Saída: 1 neurônio com ativação Sigmoide para probabilidade $\hat{y} \in (0, 1)$.

### Inicialização de Pesos e Biases
Para evitar o desvanecimento do gradiente (*vanishing gradient*) ou explosão:
- **Inicialização de Xavier/Glorot (para Sigmoide / Tanh)**:
  $$w_{ij} \sim U\left(-\sqrt{\frac{6}{n_{in} + n_{out}}}, \sqrt{\frac{6}{n_{in} + n_{out}}}\right)$$
- **Inicialização de He (para ReLU)**:
  $$w_{ij} \sim N\left(0, \sqrt{\frac{2}{n_{in}}}\right)$$
- **Biases**: Inicializar com zeros ou pequenos valores positivos ($0.01$).

## 2. Propagação Direta (Feedforward)

Para cada neurônio $j$ na camada $l$:
1. **Soma ponderada**:
   $$z_j^{(l)} = \sum_{i=1}^{n^{(l-1)}} w_{ji}^{(l)} a_i^{(l-1)} + b_j^{(l)}$$
2. **Ativação**:
   $$a_j^{(l)} = f(z_j^{(l)})$$

### Funções de Ativação e Derivadas
- **Sigmoide**:
  $$f(z) = \frac{1}{1 + e^{-z}}, \quad f'(z) = f(z)(1 - f(z)) = a(1 - a)$$
- **ReLU**:
  $$f(z) = \max(0, z), \quad f'(z) = \begin{cases} 1 & \text{se } z > 0 \\ 0 & \text{se } z \le 0 \end{cases}$$
- **Tanh**:
  $$f(z) = \tanh(z), \quad f'(z) = 1 - \tanh^2(z) = 1 - a^2$$

## 3. Função de Perda (Loss)

- **Erro Quadrático Médio (MSE)**:
  $$L_{MSE} = \frac{1}{2} (y - \hat{y})^2 \implies \frac{\partial L}{\partial \hat{y}} = (\hat{y} - y)$$
- **Entropia Cruzada Binária (BCE)** (Recomendada para classificação):
  $$L_{BCE} = -[y \ln(\hat{y} + \epsilon) + (1-y)\ln(1 - \hat{y} + \epsilon)]$$
  Quando combinada com ativação Sigmoide na saída, a derivada simplifica para:
  $$\delta^{(output)} = \hat{y} - y$$

## 4. Retropropagação do Erro (Backpropagation)

1. **Erro na Camada de Saída ($L$)**:
   $$\delta_k^{(L)} = \frac{\partial L}{\partial a_k^{(L)}} \cdot f'(z_k^{(L)})$$
   Para Sigmoide + MSE: $\delta_k = (\hat{y}_k - y_k) \cdot \hat{y}_k(1 - \hat{y}_k)$.
   Para Sigmoide + BCE: $\delta_k = \hat{y}_k - y_k$.
2. **Erro nas Camadas Ocultas ($l$)**:
   $$\delta_j^{(l)} = \left(\sum_{k} w_{kj}^{(l+1)} \delta_k^{(l+1)}\right) \cdot f'(z_j^{(l)})$$
3. **Gradientes em Relação aos Parâmetros**:
   $$\frac{\partial L}{\partial w_{ji}^{(l)}} = a_i^{(l-1)} \cdot \delta_j^{(l)}$$
   $$\frac{\partial L}{\partial b_j^{(l)}} = \delta_j^{(l)}$$
4. **Atualização dos Pesos (Gradient Descent)**:
   $$w_{ji}^{(l)} \leftarrow w_{ji}^{(l)} - \eta \frac{\partial L}{\partial w_{ji}^{(l)}}$$
   $$b_j^{(l)} \leftarrow b_j^{(l)} - \eta \frac{\partial L}{\partial b_j^{(l)}}$$
   Onde $\eta$ é a taxa de aprendizado (*learning rate*).

## 5. Cuidados Numéricos e Checklist de Depuração
- Se a perda resultar em `NaN` ou `Infinity`, verifique divisões por zero ou valores exponenciais descontrolados (`Math.exp(z)` onde $z > 700$).
- Certifique-se de que os gradientes acumulam corretamente antes de aplicar atualizações se estiver usando mini-batch.
- Valide que o erro médio de treino decai monotonicamente (ou com oscilações suaves) ao longo das épocas.
