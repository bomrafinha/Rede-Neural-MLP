# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/data/cleaner'
require_relative '../../lib/data/encoder'
require_relative '../../lib/data/splitter'
require_relative '../../lib/data/normalizer'

puts "\n[Iniciando Testes: Normalizer - Normalização Min-Max]"

# 1. Teste sintético com matriz conhecida incluindo coluna constante
train_matrix = [
  [10.0, 100.0, 5.0],
  [20.0, 200.0, 5.0],
  [30.0, 300.0, 5.0]
]

normalizer = MLPEngine::Data::Normalizer.new
normalizer.fit(train_matrix)

TestHelper.assert_equal([10.0, 100.0, 5.0], normalizer.min_values, "Min values calculados corretamente")
TestHelper.assert_equal([30.0, 300.0, 5.0], normalizer.max_values, "Max values calculados corretamente")

transformed = normalizer.transform(train_matrix)
TestHelper.assert_in_delta(0.0, transformed[0][0], 1e-6)
TestHelper.assert_in_delta(0.5, transformed[1][0], 1e-6)
TestHelper.assert_in_delta(1.0, transformed[2][0], 1e-6)

# Coluna 2 é constante (5.0): deve ser fixada em 0.0
TestHelper.assert_equal([0.0, 0.0, 0.0], transformed.map { |r| r[2] }, "Coluna constante deve resultar em 0.0")

# 2. Teste de inverse_transform
inversed = normalizer.inverse_transform(transformed)
train_matrix.each_with_index do |row, r_idx|
  row.each_with_index do |val, c_idx|
    TestHelper.assert_in_delta(val, inversed[r_idx][c_idx], 1e-5, "inverse_transform deve recuperar valor original")
  end
end

# 3. Teste no dataset real da NBA
cleaner = MLPEngine::Data::Cleaner.new
records = cleaner.process(filter_tot: true)
encoded = MLPEngine::Data::Encoder.encode_dataset(records)
split   = MLPEngine::Data::Splitter.stratified_split(encoded[:features], encoded[:targets], seed: 42)

nba_normalizer = MLPEngine::Data::Normalizer.new
norm_train = nba_normalizer.fit_transform(split[:train][:features])
norm_test  = nba_normalizer.transform(split[:test][:features])

# Todas as features normalizadas no treino devem estar estritamente em [0.0, 1.0]
norm_train.each_with_index do |row, idx|
  row.each do |val|
    TestHelper.assert(val >= 0.0 && val <= 1.0, "Valor de treino #{val} fora do intervalo [0.0, 1.0] na linha #{idx}")
  end
end

# No teste, com os parâmetros do treino, valores devem ser finitos e consistentes
norm_test.each_with_index do |row, idx|
  row.each do |val|
    TestHelper.assert(val >= 0.0 && val <= 1.0, "Valor de teste #{val} fora do intervalo [0.0, 1.0] na linha #{idx}")
  end
end

# 4. Teste de serialização to_h e from_h
hash = nba_normalizer.to_h
reconstructed = MLPEngine::Data::Normalizer.from_h(hash)
TestHelper.assert_equal(nba_normalizer.min_values, reconstructed.min_values)
TestHelper.assert_equal(nba_normalizer.max_values, reconstructed.max_values)
TestHelper.assert_equal(nba_normalizer.feature_count, reconstructed.feature_count)

TestHelper.runner.summary || exit(1)
