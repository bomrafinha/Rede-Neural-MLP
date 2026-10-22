# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/activations'

puts "\n[Iniciando Testes: Activations - Funções de Ativação e Derivadas]"

Act = MLPEngine::MLP::Activations

# 1. Sigmoide
# \sigma(0) = 0.5
TestHelper.assert_in_delta(0.5, Act.sigmoid(0), 1e-6)
# Limites assintóticos
TestHelper.assert_in_delta(1.0, Act.sigmoid(100), 1e-4)
TestHelper.assert_in_delta(0.0, Act.sigmoid(-100), 1e-4)
# Derivada em z=0: \sigma'(0) = 0.5 * (1 - 0.5) = 0.25
TestHelper.assert_in_delta(0.25, Act.sigmoid_prime(0), 1e-6)
# Validação numérica de derivada por diferenças finitas: f'(z) \approx (f(z+h) - f(z-h))/(2h)
h = 1e-5
z_val = 1.2
num_deriv = (Act.sigmoid(z_val + h) - Act.sigmoid(z_val - h)) / (2 * h)
TestHelper.assert_in_delta(num_deriv, Act.sigmoid_prime(z_val), 1e-5, "Derivada analítica da Sigmoide deve bater com numérica")

# 2. ReLU
TestHelper.assert_equal(0.0, Act.relu(-3.5))
TestHelper.assert_equal(0.0, Act.relu(0.0))
TestHelper.assert_equal(4.2, Act.relu(4.2))

TestHelper.assert_equal(0.0, Act.relu_prime(-2.0))
TestHelper.assert_equal(1.0, Act.relu_prime(2.0))

# 3. Tanh
TestHelper.assert_in_delta(0.0, Act.tanh(0), 1e-6)
TestHelper.assert_in_delta(Math.tanh(1.5), Act.tanh(1.5), 1e-6)
# Derivada em z=0: 1 - tanh(0)^2 = 1.0
TestHelper.assert_in_delta(1.0, Act.tanh_prime(0), 1e-6)
# Diferença finita para Tanh
num_deriv_tanh = (Act.tanh(z_val + h) - Act.tanh(z_val - h)) / (2 * h)
TestHelper.assert_in_delta(num_deriv_tanh, Act.tanh_prime(z_val), 1e-5, "Derivada analítica de Tanh deve bater com numérica")

# 4. Roteamento dinâmico
TestHelper.assert_equal(Act.sigmoid(0.5), Act.activate(:sigmoid, 0.5))
TestHelper.assert_equal(Act.relu(0.5), Act.activate(:relu, 0.5))
TestHelper.assert_equal(Act.tanh(0.5), Act.activate(:tanh, 0.5))

TestHelper.assert_equal(Act.sigmoid_prime(0.5), Act.derivative(:sigmoid, 0.5))
TestHelper.assert_equal(Act.relu_prime(0.5), Act.derivative(:relu, 0.5))
TestHelper.assert_equal(Act.tanh_prime(0.5), Act.derivative(:tanh, 0.5))

TestHelper.runner.summary || exit(1)
