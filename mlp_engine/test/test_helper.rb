# frozen_string_literal: true

##
# Helper de testes em Ruby Puro (Zero Dependências Externas).
# Fornece asserções matemáticas e primitivas para toda a suíte de testes do motor MLP.
#

# Adiciona o diretório lib ao LOAD_PATH para permitir require relativo limpo
$LOAD_PATH.unshift File.expand_path('../lib', __dir__)

require_relative '../lib/errors'
require_relative '../lib/logger'

module TestHelper
  DEFAULT_SEED = 42

  ##
  # Retorna uma nova instância de Random configurada com semente determinística.
  #
  def self.random_generator(seed = DEFAULT_SEED)
    Random.new(seed)
  end

  ##
  # Executa um bloco de testes e contabiliza sucessos e falhas.
  #
  class Runner
    attr_reader :passed_count, :failed_count, :errors

    def initialize
      @passed_count = 0
      @failed_count = 0
      @errors = []
    end

    def record_pass
      @passed_count += 1
      print '.'
    end

    def record_failure(message, location)
      @failed_count += 1
      @errors << { message: message, location: location }
      print 'F'
    end

    def summary
      puts "\n"
      puts '=' * 60
      puts "Resultado dos Testes: #{@passed_count} passou, #{@failed_count} falhou (Total: #{@passed_count + @failed_count})"
      puts '=' * 60

      if @failed_count.positive?
        puts "\nFalhas Detalhadas:"
        @errors.each_with_index do |err, idx|
          puts "#{idx + 1}) #{err[:message]}"
          puts "   Em: #{err[:location]}"
        end
        false
      else
        puts "Todos os testes foram executados com sucesso!"
        true
      end
    end
  end

  @runner = Runner.new

  class << self
    attr_reader :runner

    def reset_runner!
      @runner = Runner.new
    end

    def assert(condition, message = "Asserção falhou")
      if condition
        runner.record_pass
      else
        location = caller_locations(1, 1).first.to_s
        runner.record_failure(message, location)
      end
    end

    def assert_equal(expected, actual, message = nil)
      msg = message || "Esperado: #{expected.inspect}, mas obteve: #{actual.inspect}"
      assert(expected == actual, msg)
    end

    def assert_in_delta(expected, actual, delta = 1e-5, message = nil)
      diff = (expected - actual).abs
      msg = message || "Diferença #{diff} excede o delta permitido #{delta} (Esperado: #{expected}, Obtido: #{actual})"
      assert(diff <= delta, msg)
    end

    def assert_raises(expected_exception_class, message = nil)
      raised = false
      actual_err = nil
      begin
        yield
      rescue expected_exception_class => e
        raised = true
        actual_err = e
      rescue StandardError => e
        actual_err = e
      end

      msg = message || "Esperava exceção #{expected_exception_class}, mas recebeu #{actual_err ? actual_err.class : 'nenhuma'}"
      assert(raised, msg)
    end

    def assert_finite(value_or_array, message = "Valor não é finito")
      elements = value_or_array.is_a?(Array) ? value_or_array.flatten : [value_or_array]
      all_finite = elements.all? { |val| val.is_a?(Numeric) && !val.nan? && !val.infinite? }
      assert(all_finite, message)
    end
  end
end
