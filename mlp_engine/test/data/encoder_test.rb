# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/data/cleaner'
require_relative '../../lib/data/encoder'

puts "\n[Iniciando Testes: Encoder - Codificação de Atributos]"

# 1. Teste de codificação de alvo
TestHelper.assert_equal(1.0, MLPEngine::Data::Encoder.encode_target('Good'))
TestHelper.assert_equal(1.0, MLPEngine::Data::Encoder.encode_target('good'))
TestHelper.assert_equal(0.0, MLPEngine::Data::Encoder.encode_target('Bad'))
TestHelper.assert_equal(0.0, MLPEngine::Data::Encoder.encode_target('bad'))

TestHelper.assert_raises(MLPEngine::DataValidationError) do
  MLPEngine::Data::Encoder.encode_target('Unknown')
end

# 2. Teste de codificação One-Hot de posições
# Ordem esperada: [Pos_PG, Pos_SG, Pos_SF, Pos_PF, Pos_C]
TestHelper.assert_equal([1.0, 0.0, 0.0, 0.0, 0.0], MLPEngine::Data::Encoder.encode_position('PG'))
TestHelper.assert_equal([0.0, 1.0, 0.0, 0.0, 0.0], MLPEngine::Data::Encoder.encode_position('SG'))
TestHelper.assert_equal([0.0, 0.0, 1.0, 0.0, 0.0], MLPEngine::Data::Encoder.encode_position('SF'))
TestHelper.assert_equal([0.0, 0.0, 0.0, 1.0, 0.0], MLPEngine::Data::Encoder.encode_position('PF'))
TestHelper.assert_equal([0.0, 0.0, 0.0, 0.0, 1.0], MLPEngine::Data::Encoder.encode_position('C'))

# Posições híbridas mapeadas para a primária
TestHelper.assert_equal([0.0, 0.0, 1.0, 0.0, 0.0], MLPEngine::Data::Encoder.encode_position('SF-SG'))
TestHelper.assert_equal([0.0, 0.0, 0.0, 1.0, 0.0], MLPEngine::Data::Encoder.encode_position('PF-SF'))
TestHelper.assert_equal([0.0, 1.0, 0.0, 0.0, 0.0], MLPEngine::Data::Encoder.encode_position('SG-PG'))

# 3. Teste do dataset completo codificado
cleaner = MLPEngine::Data::Cleaner.new
records = cleaner.process(filter_tot: true)
encoded = MLPEngine::Data::Encoder.encode_dataset(records)

TestHelper.assert_equal(records.size, encoded[:features].size, "Número de linhas de features deve coincidir com records")
TestHelper.assert_equal(records.size, encoded[:targets].size, "Número de alvos deve coincidir com records")
TestHelper.assert_equal(records.size, encoded[:metadata].size, "Número de metadados deve coincidir com records")

# 26 features numéricas + 5 features One-Hot = 31 features
TestHelper.assert_equal(31, encoded[:feature_names].size, "Devem existir exatamente 31 atributos codificados")
encoded[:features].each_with_index do |row, idx|
  TestHelper.assert_equal(31, row.size, "Linha #{idx} de features deve ter tamanho 31")
  TestHelper.assert_finite(row, "Linha #{idx} de features deve conter apenas valores finitos")
end

# Metadados não devem vazar para as features
TestHelper.assert(encoded[:metadata].first.key?(:player), "Metadados devem conter o nome do jogador")
TestHelper.assert(encoded[:metadata].first.key?(:team), "Metadados devem conter a equipe")

TestHelper.runner.summary || exit(1)
