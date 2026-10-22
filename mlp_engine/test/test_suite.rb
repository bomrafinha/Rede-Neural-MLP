# frozen_string_literal: true

##
# Suíte Completa de Testes Unitários do Motor MLP em Ruby Puro.
# Executa todos os testes do repositório em sequência e relata o resultado geral.
#
# Uso:
#   ruby -Imlp_engine/lib mlp_engine/test/test_suite.rb
#

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require_relative 'test_helper'

puts "=================================================================="
puts "      SUÍTE DE TESTES UNITÁRIOS — MOTOR MLP (RUBY PURO)          "
puts "=================================================================="

start_time = Process.clock_gettime(Process::CLOCK_MONOTONIC)

test_files = [
  'errors_and_logger_test.rb',
  'data/cleaner_test.rb',
  'data/encoder_test.rb',
  'data/splitter_test.rb',
  'data/normalizer_test.rb',
  'mlp/math_utils_test.rb',
  'mlp/activations_test.rb',
  'mlp/losses_test.rb',
  'mlp/layer_test.rb',
  'mlp/gradient_check_test.rb',
  'mlp/xor_test.rb',
  'mlp/serialization_test.rb',
  'evaluation/metrics_test.rb',
  'evaluation/feature_importance_test.rb'
]

test_files.each do |file|
  full_path = File.expand_path(file, __dir__)
  require full_path
end

elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start_time

puts "\n=================================================================="
puts "              RELATÓRIO GERAL DA SUÍTE DE TESTES                 "
puts "=================================================================="
puts "Tempo total de execução: #{elapsed.round(3)}s"
if TestHelper.runner.summary
  puts "\n>>> SUCESSO ABSOLUTO: 100% dos testes passaram com rigor NASA! <<<"
  exit(0)
else
  puts "\n>>> FALHA: Alguns testes falharam. Verifique os detalhes acima. <<<"
  exit(1)
end
