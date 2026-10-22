# frozen_string_literal: true

require_relative 'test_helper'
require 'stringio'

puts "\n[Iniciando Testes: Hierarquia de Erros e Logger]"

# Teste 1: Hierarquia de Exceções
begin
  err = MLPEngine::DataValidationError.new("Coluna ausente", { column: "FG%" })
  TestHelper.assert(err.is_a?(MLPEngine::Error), "DataValidationError deve herdar de MLPEngine::Error")
  TestHelper.assert(err.is_a?(StandardError), "DataValidationError deve herdar de StandardError")
  TestHelper.assert_equal({ column: "FG%" }, err.context, "O contexto deve ser retornado corretamente")
  TestHelper.assert(err.message.include?("Coluna ausente"), "A mensagem principal deve constar no erro")
  TestHelper.assert(err.message.include?("FG%"), "O contexto formatado deve constar na mensagem")

  dim_err = MLPEngine::DimensionMismatchError.new("Dimensão incompatível", { expected: 10, got: 5 })
  TestHelper.assert(dim_err.is_a?(MLPEngine::Error), "DimensionMismatchError deve herdar de MLPEngine::Error")

  num_err = MLPEngine::NumericalInstabilityError.new("Valor NaN detectado")
  TestHelper.assert(num_err.is_a?(MLPEngine::Error), "NumericalInstabilityError deve herdar de MLPEngine::Error")

  io_err = MLPEngine::FileIOError.new("Arquivo não encontrado")
  TestHelper.assert(io_err.is_a?(MLPEngine::Error), "FileIOError deve herdar de MLPEngine::Error")
end

# Teste 2: assert_raises com exceções customizadas
TestHelper.assert_raises(MLPEngine::DataValidationError) do
  raise MLPEngine::DataValidationError.new("Teste de disparo de erro")
end

# Teste 3: Logger e MultiIO
begin
  temp_log_path = File.expand_path('../../output/test_execution.log', __dir__)
  FileUtils.rm_f(temp_log_path)

  logger = MLPEngine::AppLogger.create_logger(temp_log_path)
  logger.info("Mensagem de teste de INFO")
  logger.warn("Mensagem de teste de WARN")
  logger.error("Mensagem de teste de ERROR")

  TestHelper.assert(File.exist?(temp_log_path), "O arquivo de log de teste deve ser criado fisicamente")
  content = File.read(temp_log_path)
  TestHelper.assert(content.include?("[INFO ] Mensagem de teste de INFO"), "Log deve conter a linha de INFO")
  TestHelper.assert(content.include?("[WARN ] Mensagem de teste de WARN"), "Log deve conter a linha de WARN")
  TestHelper.assert(content.include?("[ERROR] Mensagem de teste de ERROR"), "Log deve conter a linha de ERROR")

  FileUtils.rm_f(temp_log_path)
end

TestHelper.runner.summary || exit(1)
