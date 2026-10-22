# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/network'

puts "\n[Iniciando Testes: Gradient Checking - Rigor 'Nível NASA' por Diferenças Finitas]"

def compute_loss_for_input(net, x, y)
  prob = net.forward(x)
  if net.loss_type == :bce
    MLPEngine::MLP::Losses.bce(y, prob)
  else
    MLPEngine::MLP::Losses.mse(y, prob)
  end
end

def perform_gradient_check(loss_type, hidden_activation)
  rng = Random.new(1234)
  net = MLPEngine::MLP::Network.new(loss_type: loss_type)
  # Topologia: 3 entradas -> 4 ocultos -> 1 saída
  net.add_layer(MLPEngine::MLP::Layer.new(3, 4, activation: hidden_activation, rng: rng, initial_bias: 0.05))
  net.add_layer(MLPEngine::MLP::Layer.new(4, 1, activation: :sigmoid, rng: rng, initial_bias: -0.02))

  x = [0.35, -0.62, 0.81]
  y = 1.0

  # 1. Gradientes Analíticos via Backpropagation
  net.layers.each(&:reset_gradients!)
  net.forward(x)
  net.backward(y)

  epsilon = 1e-6
  max_rel_error = 0.0

  # 2. Varredura de todos os parâmetros para comparação com Diferenças Finitas
  net.layers.each_with_index do |layer, l_idx|
    # Verificação de Pesos
    layer.weights.each_with_index do |row, j|
      row.each_with_index do |_w_val, i|
        original_w = layer.weights[j][i]
        ana_grad = layer.d_weights[j][i]

        # f(w + \epsilon)
        layer.weights[j][i] = original_w + epsilon
        loss_plus = compute_loss_for_input(net, x, y)

        # f(w - \epsilon)
        layer.weights[j][i] = original_w - epsilon
        loss_minus = compute_loss_for_input(net, x, y)

        # Restaura peso original
        layer.weights[j][i] = original_w

        # Gradiente numérico
        num_grad = (loss_plus - loss_minus) / (2.0 * epsilon)

        # Erro relativo
        denom = [ana_grad.abs, num_grad.abs, 1e-8].max
        rel_err = (ana_grad - num_grad).abs / denom
        max_rel_error = rel_err if rel_err > max_rel_error

        TestHelper.assert(
          rel_err < 1e-5,
          "Erro relativo de gradiente excessivo em Layer #{l_idx} W[#{j}][#{i}]: " \
          "Analítico=#{ana_grad}, Numérico=#{num_grad}, Erro Relativo=#{rel_err}"
        )
      end
    end

    # Verificação de Biases
    layer.biases.each_with_index do |_b_val, j|
      original_b = layer.biases[j]
      ana_grad = layer.d_biases[j]

      # f(b + \epsilon)
      layer.biases[j] = original_b + epsilon
      loss_plus = compute_loss_for_input(net, x, y)

      # f(b - \epsilon)
      layer.biases[j] = original_b - epsilon
      loss_minus = compute_loss_for_input(net, x, y)

      # Restaura bias
      layer.biases[j] = original_b

      num_grad = (loss_plus - loss_minus) / (2.0 * epsilon)
      denom = [ana_grad.abs, num_grad.abs, 1e-8].max
      rel_err = (ana_grad - num_grad).abs / denom
      max_rel_error = rel_err if rel_err > max_rel_error

      TestHelper.assert(
        rel_err < 1e-5,
        "Erro relativo de bias excessivo em Layer #{l_idx} Bias[#{j}]: " \
        "Analítico=#{ana_grad}, Numérico=#{num_grad}, Erro Relativo=#{rel_err}"
      )
    end
  end

  puts "Gradient Check (#{loss_type} + #{hidden_activation}): Maior erro relativo = #{sprintf('%.2e', max_rel_error)}"
end

# Teste 1: BCE + Tanh na oculta + Sigmoide na saída
perform_gradient_check(:bce, :tanh)

# Teste 2: BCE + Sigmoide na oculta + Sigmoide na saída
perform_gradient_check(:bce, :sigmoid)

# Teste 3: MSE + Sigmoide na oculta + Sigmoide na saída
perform_gradient_check(:mse, :sigmoid)

TestHelper.runner.summary || exit(1)
