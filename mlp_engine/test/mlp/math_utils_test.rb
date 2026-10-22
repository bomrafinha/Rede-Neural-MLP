# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/mlp/math_utils'

puts "\n[Iniciando Testes: MathUtils - Álgebra Linear e Funções Defensivas]"

MU = MLPEngine::MLP::MathUtils

# 1. Teste de clamp
TestHelper.assert_equal(5.0, MU.clamp(5, 0, 10))
TestHelper.assert_equal(0.0, MU.clamp(-5, 0, 10))
TestHelper.assert_equal(10.0, MU.clamp(15, 0, 10))

# 2. Teste de safe_exp
TestHelper.assert_in_delta(1.0, MU.safe_exp(0), 1e-6)
TestHelper.assert_in_delta(Math::E, MU.safe_exp(1), 1e-6)
# Grandezas extremas não devem explodir para Infinity nem lançar exceção
val_large = MU.safe_exp(10_000)
TestHelper.assert(val_large.finite?, "safe_exp de valor alto deve ser finito")
val_small = MU.safe_exp(-10_000)
TestHelper.assert(val_small.finite? && val_small >= 0.0, "safe_exp de valor negativo extremo deve ser finito e não-negativo")

# 3. Teste de safe_log
TestHelper.assert_in_delta(0.0, MU.safe_log(1), 1e-6)
TestHelper.assert(MU.safe_log(0).finite?, "safe_log(0) não deve retornar -Infinity")
TestHelper.assert(MU.safe_log(-10).finite?, "safe_log de negativo não deve falhar")

# 4. Teste de assert_finite!
TestHelper.assert(MU.assert_finite!([1.0, 2.5, -3.2]))
TestHelper.assert_raises(MLPEngine::NumericalInstabilityError) do
  MU.assert_finite!([1.0, Float::NAN, 3.0])
end
TestHelper.assert_raises(MLPEngine::NumericalInstabilityError) do
  MU.assert_finite!([1.0, Float::INFINITY, 3.0])
end

# 5. Testes de operações vetoriais
vec_a = [1.0, 2.0, 3.0]
vec_b = [4.0, 5.0, 6.0]

# dot_product: 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
TestHelper.assert_in_delta(32.0, MU.dot_product(vec_a, vec_b), 1e-6)

# vector_add: [5, 7, 9]
TestHelper.assert_equal([5.0, 7.0, 9.0], MU.vector_add(vec_a, vec_b))

# vector_sub: [-3, -3, -3]
TestHelper.assert_equal([-3.0, -3.0, -3.0], MU.vector_sub(vec_a, vec_b))

# hadamard_product: [4, 10, 18]
TestHelper.assert_equal([4.0, 10.0, 18.0], MU.hadamard_product(vec_a, vec_b))

# scalar_mult: 2 * [1, 2, 3] = [2, 4, 6]
TestHelper.assert_equal([2.0, 4.0, 6.0], MU.scalar_mult(2.0, vec_a))

# matrix_vector_mult
matrix = [
  [1.0, 2.0, 3.0],
  [4.0, 5.0, 6.0]
]
# Linha 1: 1*1 + 2*2 + 3*3 = 14
# Linha 2: 4*1 + 5*2 + 6*3 = 32
res = MU.matrix_vector_mult(matrix, vec_a)
TestHelper.assert_equal([14.0, 32.0], res)

# Incompatibilidade de dimensões
TestHelper.assert_raises(MLPEngine::DimensionMismatchError) do
  MU.dot_product([1.0, 2.0], [1.0, 2.0, 3.0])
end
TestHelper.assert_raises(MLPEngine::DimensionMismatchError) do
  MU.matrix_vector_mult(matrix, [1.0, 2.0])
end

TestHelper.runner.summary || exit(1)
