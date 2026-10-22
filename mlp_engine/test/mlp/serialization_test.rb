# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/network'

puts "\n[Iniciando Testes: Serialization - Persistência JSON do Modelo]"

temp_model_path = File.expand_path('../../output/test_model.json', __dir__)
FileUtils.rm_f(temp_model_path)

# 1. Cria e configura uma rede original
rng = Random.new(99)
original_net = MLPEngine::MLP::Network.new(loss_type: :bce)
original_net.add_layer(MLPEngine::MLP::Layer.new(4, 3, activation: :relu, rng: rng))
original_net.add_layer(MLPEngine::MLP::Layer.new(3, 1, activation: :sigmoid, rng: rng))

norm_params = {
  'min_values' => [1.0, 2.0, 3.0, 4.0],
  'max_values' => [10.0, 20.0, 30.0, 40.0],
  'feature_count' => 4
}
original_net.set_normalizer_params(norm_params)

# 2. Salva em JSON
original_net.save_json(temp_model_path)
TestHelper.assert(File.exist?(temp_model_path), "Arquivo de modelo deve existir fisicamente")

# 3. Carrega em nova instância
loaded_net = MLPEngine::MLP::Network.load_json(temp_model_path)
TestHelper.assert_equal(original_net.loss_type, loaded_net.loss_type)
TestHelper.assert_equal(original_net.layers.size, loaded_net.layers.size)
TestHelper.assert_equal(original_net.normalizer_params, loaded_net.normalizer_params)

# 4. Compara pesos e biases de cada camada
original_net.layers.each_with_index do |orig_layer, idx|
  loaded_layer = loaded_net.layers[idx]
  TestHelper.assert_equal(orig_layer.input_size, loaded_layer.input_size)
  TestHelper.assert_equal(orig_layer.output_size, loaded_layer.output_size)
  TestHelper.assert_equal(orig_layer.activation_name, loaded_layer.activation_name)
  TestHelper.assert_equal(orig_layer.weights, loaded_layer.weights)
  TestHelper.assert_equal(orig_layer.biases, loaded_layer.biases)
end

# 5. Compara predições em entrada de teste
sample_input = [0.2, 0.5, 0.8, 0.1]
orig_pred = original_net.forward(sample_input)
loaded_pred = loaded_net.forward(sample_input)
TestHelper.assert_in_delta(orig_pred, loaded_pred, 1e-9, "Predições da rede carregada devem ser matematicamente idênticas")

FileUtils.rm_f(temp_model_path)

TestHelper.runner.summary || exit(1)
