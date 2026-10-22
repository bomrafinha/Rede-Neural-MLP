# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/losses'

puts "\n[Iniciando Testes: Losses - Funções de Custo MSE e BCE]"

L = MLPEngine::MLP::Losses

# 1. Testes de MSE
# Acerto perfeito: y=1, pred=1 -> L=0
TestHelper.assert_in_delta(0.0, L.mse(1.0, 1.0), 1e-7)
TestHelper.assert_in_delta(0.0, L.mse(0.0, 0.0), 1e-7)
# Erro total: y=1, pred=0 -> L = 0.5 * (0 - 1)^2 = 0.5
TestHelper.assert_in_delta(0.5, L.mse(1.0, 0.0), 1e-7)
# Caso intermediário: y=1, pred=0.6 -> L = 0.5 * (0.6 - 1)^2 = 0.5 * 0.16 = 0.08
TestHelper.assert_in_delta(0.08, L.mse(1.0, 0.6), 1e-7)

# Gradiente analítico do MSE: pred - y
TestHelper.assert_in_delta(-0.4, L.mse_prime(1.0, 0.6), 1e-7)
# Verificação numérica de gradiente
h = 1e-5
p_val = 0.6
num_grad_mse = (L.mse(1.0, p_val + h) - L.mse(1.0, p_val - h)) / (2 * h)
TestHelper.assert_in_delta(num_grad_mse, L.mse_prime(1.0, p_val), 1e-5)

# 2. Testes de BCE
# Acerto praticamente perfeito: y=1, pred=0.999999 -> L ~ 0
TestHelper.assert(L.bce(1.0, 0.999999) < 1e-4, "BCE de predição correta deve ser próximo a zero")
TestHelper.assert(L.bce(0.0, 0.000001) < 1e-4, "BCE de predição correta classe 0 deve ser próximo a zero")
# Predição ambígua: y=1, pred=0.5 -> -ln(0.5) = ln(2) = 0.693147...
TestHelper.assert_in_delta(Math.log(2.0), L.bce(1.0, 0.5), 1e-5)
# Erro extremo protegido: y=1, pred=0.0 -> não deve lançar exceção nem retornar Infinity
loss_extreme = L.bce(1.0, 0.0)
TestHelper.assert(loss_extreme.finite? && loss_extreme > 10.0, "BCE extremo deve ser finito")

# Verificação numérica do gradiente do BCE
num_grad_bce = (L.bce(1.0, p_val + h) - L.bce(1.0, p_val - h)) / (2 * h)
TestHelper.assert_in_delta(num_grad_bce, L.bce_prime(1.0, p_val), 1e-4)

# 3. Teste do Delta Simplificado na Saída
# Para BCE + Sigmoide: delta = y_pred - y_true
delta_bce = L.output_delta(:bce, 1.0, 0.7)
TestHelper.assert_in_delta(-0.3, delta_bce, 1e-7)

delta_mse = L.output_delta(:mse, 1.0, 0.7)
# (0.7 - 1.0) * (0.7 * 0.3) = -0.3 * 0.21 = -0.063
TestHelper.assert_in_delta(-0.063, delta_mse, 1e-7)

# 4. Perda média em lote (Array)
y_trues = [1.0, 0.0, 1.0]
y_preds = [0.8, 0.1, 0.9]
bce_batch = L.bce(y_trues, y_preds)
TestHelper.assert(bce_batch.finite? && bce_batch > 0.0)

TestHelper.runner.summary || exit(1)
