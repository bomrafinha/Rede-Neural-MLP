# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/data/cleaner'
require_relative '../../lib/data/encoder'
require_relative '../../lib/data/splitter'

puts "\n[Iniciando Testes: Splitter - Divisão Estratificada]"

cleaner = MLPEngine::Data::Cleaner.new
records = cleaner.process(filter_tot: true)
encoded = MLPEngine::Data::Encoder.encode_dataset(records)

features = encoded[:features]
targets  = encoded[:targets]
metadata = encoded[:metadata]

# 1. Executa a divisão estratificada (80/20)
split = MLPEngine::Data::Splitter.stratified_split(features, targets, metadata, train_ratio: 0.8, seed: 42)

train_data = split[:train]
test_data  = split[:test]

# 2. Validação de proporções de amostras
total_samples = features.size
expected_train_size = (total_samples * 0.8).round # 508 * 0.8 = 406.4 -> 406
TestHelper.assert_in_delta(expected_train_size, train_data[:features].size, 2, "Tamanho do conjunto de treino deve ser ~80%")
TestHelper.assert_equal(total_samples, train_data[:features].size + test_data[:features].size, "A soma de treino e teste deve totalizar exatamente o total de amostras")

# 3. Validação rigorosa de ausência de vazamento (Zero Data Leakage)
train_indices = train_data[:indices]
test_indices  = test_data[:indices]
overlap = train_indices & test_indices
TestHelper.assert(overlap.empty?, "Não deve haver nenhum índice compartilhado entre treino e teste")

# 4. Validação de estratificação das classes
train_good_count = train_data[:targets].count(1.0)
test_good_count  = test_data[:targets].count(1.0)
train_prop = train_good_count.to_f / train_data[:targets].size
test_prop  = test_good_count.to_f / test_data[:targets].size

TestHelper.assert_in_delta(train_prop, test_prop, 0.02, "A proporção da classe Good no treino e no teste deve ser estatisticamente equilibrada")
TestHelper.assert(train_good_count > 0, "Conjunto de treino deve conter exemplos da classe Good")
TestHelper.assert(test_good_count > 0, "Conjunto de teste deve conter exemplos da classe Good")

# 5. Validação de determinismo da semente (Seed)
split_again = MLPEngine::Data::Splitter.stratified_split(features, targets, metadata, train_ratio: 0.8, seed: 42)
TestHelper.assert_equal(train_indices, split_again[:train][:indices], "Mesma semente deve produzir rigorosamente a mesma partição")

split_diff_seed = MLPEngine::Data::Splitter.stratified_split(features, targets, metadata, train_ratio: 0.8, seed: 999)
TestHelper.assert(train_indices != split_diff_seed[:train][:indices], "Sementes distintas devem gerar ordens diferentes")

TestHelper.runner.summary || exit(1)
