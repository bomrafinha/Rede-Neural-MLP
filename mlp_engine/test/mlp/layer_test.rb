# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/layer'

puts "\n[Iniciando Testes: Layer - Estrutura da Camada e Inicialização]"

rng = Random.new(42)

# 1. Teste de Camada com Ativação Sigmoide (Inicialização Xavier)
layer_sig = MLPEngine::MLP::Layer.new(10, 4, activation: :sigmoid, rng: rng, initial_bias: 0.01)
TestHelper.assert_equal(10, layer_sig.input_size)
TestHelper.assert_equal(4, layer_sig.output_size)
TestHelper.assert_equal(:sigmoid, layer_sig.activation_name)
TestHelper.assert_equal(4, layer_sig.weights.size)
TestHelper.assert_equal(10, layer_sig.weights.first.size)
TestHelper.assert_equal(4, layer_sig.biases.size)
TestHelper.assert_equal([0.01, 0.01, 0.01, 0.01], layer_sig.biases)

# Xavier limit: sqrt(6 / (10 + 4)) = sqrt(6/14) = ~0.6546
limit_xavier = Math.sqrt(6.0 / (10 + 4))
layer_sig.weights.flatten.each do |w|
  TestHelper.assert(w.abs <= limit_xavier, "Peso #{w} excede o limite de Xavier #{limit_xavier}")
end

# 2. Teste de Camada com Ativação ReLU (Inicialização He)
layer_relu = MLPEngine::MLP::Layer.new(16, 8, activation: :relu, rng: Random.new(123))
TestHelper.assert_equal(8, layer_relu.weights.size)
TestHelper.assert_equal(16, layer_relu.weights.first.size)
# He std_dev: sqrt(2/16) = ~0.3535. Pesos devem ser finitos e com variação razoável
all_weights = layer_relu.weights.flatten
TestHelper.assert_finite(all_weights)
mean = all_weights.sum / all_weights.size
TestHelper.assert(mean.abs < 0.2, "Média dos pesos de He deve ser próxima de zero")

# 3. Teste do Forward Pass
in_vec = Array.new(10) { |i| (i + 1) * 0.1 }
out_act = layer_sig.forward(in_vec)
TestHelper.assert_equal(4, out_act.size)
TestHelper.assert_equal(in_vec, layer_sig.cached_inputs)
TestHelper.assert_equal(4, layer_sig.cached_z.size)
TestHelper.assert_equal(out_act, layer_sig.cached_activations)
out_act.each do |a|
  TestHelper.assert(a > 0.0 && a < 1.0, "Ativação Sigmoide deve estar em (0, 1)")
end

# 4. Teste de acumulação de gradientes
deltas = [0.1, -0.2, 0.05, -0.01]
layer_sig.accumulate_gradients(deltas)
TestHelper.assert_equal(deltas, layer_sig.d_biases)
# d_weights[0][0] deve ser deltas[0] * in_vec[0] = 0.1 * 0.1 = 0.01
TestHelper.assert_in_delta(0.01, layer_sig.d_weights[0][0], 1e-6)

# 5. Serialização to_h e from_h
hash = layer_sig.to_h
restored = MLPEngine::MLP::Layer.from_h(hash)
TestHelper.assert_equal(layer_sig.input_size, restored.input_size)
TestHelper.assert_equal(layer_sig.output_size, restored.output_size)
TestHelper.assert_equal(layer_sig.activation_name, restored.activation_name)
TestHelper.assert_equal(layer_sig.weights, restored.weights)
TestHelper.assert_equal(layer_sig.biases, restored.biases)

TestHelper.runner.summary || exit(1)
