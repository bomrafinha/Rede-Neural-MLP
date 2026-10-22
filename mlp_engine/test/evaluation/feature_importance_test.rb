# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/network'
require_relative '../../lib/evaluation/feature_importance'

puts "\n[Iniciando Testes: FeatureImportance - Interpretabilidade]"

# 1. Cria uma rede conhecida com 3 features de entrada
rng = Random.new(42)
net = MLPEngine::MLP::Network.new(loss_type: :bce)
layer1 = MLPEngine::MLP::Layer.new(3, 2, activation: :tanh, rng: rng)
# Define pesos manuais na camada 1:
# Neurônio 1: [10.0, 1.0, 0.0]
# Neurônio 2: [ 5.0, 2.0, 0.5]
# Soma absoluta feature 0: 10 + 5 = 15.0 (maior importância)
# Soma absoluta feature 1: 1 + 2 = 3.0
# Soma absoluta feature 2: 0 + 0.5 = 0.5 (menor importância)
layer1.weights = [
  [10.0, 1.0, 0.0],
  [5.0, 2.0, 0.5]
]
layer1.biases = [0.0, 0.0]
net.add_layer(layer1)
net.add_layer(MLPEngine::MLP::Layer.new(2, 1, activation: :sigmoid, rng: rng))

feature_names = %w[PTS MP Age]
fi = MLPEngine::Evaluation::FeatureImportance.new(net, feature_names)

# 2. Teste de importância por magnitude de pesos
weights_ranking = fi.compute_by_weights
TestHelper.assert_equal('PTS', weights_ranking[0][:name], "PTS deve ser o atributo mais importante")
TestHelper.assert_in_delta(15.0, weights_ranking[0][:score], 1e-6)
TestHelper.assert_equal('MP', weights_ranking[1][:name])
TestHelper.assert_in_delta(3.0, weights_ranking[1][:score], 1e-6)
TestHelper.assert_equal('Age', weights_ranking[2][:name])
TestHelper.assert_in_delta(0.5, weights_ranking[2][:score], 1e-6)

# 3. Teste de formatação de tabela
table_str = fi.to_table
TestHelper.assert(table_str.include?('RANKING DE IMPORTÂNCIA'), "Tabela deve conter cabeçalho")
TestHelper.assert(table_str.include?('PTS'), "Tabela deve conter PTS")

TestHelper.runner.summary || exit(1)
