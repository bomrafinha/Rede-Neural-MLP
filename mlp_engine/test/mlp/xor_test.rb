# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/network'

puts "\n[Iniciando Testes: Problema Não-Linear do XOR]"

# 1. Dataset da tabela-verdade do XOR
xor_inputs = [
  [0.0, 0.0],
  [0.0, 1.0],
  [1.0, 0.0],
  [1.0, 1.0]
]

xor_targets = [0.0, 1.0, 1.0, 0.0]

# 2. Instancia a rede: [2, 4, 1] com BCE e SGD com Momentum
rng = Random.new(42)
net = MLPEngine::MLP::Network.new(loss_type: :bce)
net.add_layer(MLPEngine::MLP::Layer.new(2, 4, activation: :tanh, rng: rng, initial_bias: 0.0))
net.add_layer(MLPEngine::MLP::Layer.new(4, 1, activation: :sigmoid, rng: rng, initial_bias: 0.0))

optimizer = MLPEngine::MLP::SGD.new(0.5, momentum: 0.3)

# 3. Treina o XOR
history = net.train(
  xor_inputs,
  xor_targets,
  epochs: 1500,
  learning_rate: 0.5,
  batch_size: 1,
  optimizer: optimizer,
  patience: nil,
  verbose: false,
  seed: 42
)

final_loss = history[:train_loss].last
puts "Perda final no XOR após #{history[:epochs].last} épocas: #{final_loss.round(6)}"

# 4. Verificação de convergência com perda < 0.05
TestHelper.assert(final_loss < 0.05, "A perda média no XOR deve convergir para < 0.05 (obtido: #{final_loss})")

# 5. Verificação de 100% de acerto nas 4 previsões
xor_inputs.each_with_index do |input, idx|
  expected = xor_targets[idx].to_i
  prob = net.forward(input)
  predicted = net.predict(input, 0.5)

  puts "XOR #{input.inspect} -> Previsto: #{predicted} (Prob: #{prob.round(4)}), Esperado: #{expected}"
  TestHelper.assert_equal(expected, predicted, "Previsão do XOR para #{input} deve ser #{expected}")
end

TestHelper.runner.summary || exit(1)
