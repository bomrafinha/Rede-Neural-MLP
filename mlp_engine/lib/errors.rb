# frozen_string_literal: true

##
# Módulo principal da Rede Neural MLP em Ruby Puro.
# Este arquivo define a hierarquia de exceções customizadas para garantir
# tratamento robusto de erros e mensagens ricas em contexto operacional e matemático.
#
module MLPEngine
  ##
  # Exceção base de onde todas as exceções do motor MLPEngine herdam.
  # Permite capturar genericamente qualquer erro emitido pelo motor.
  #
  class Error < StandardError
    attr_reader :context

    ##
    # Inicializa o erro com mensagem explicativa e hash opcional de contexto.
    # @param message [String] Descrição detalhada do erro.
    # @param context [Hash] Informações contextuais (índices, valores, arquivos, dimensões).
    #
    def initialize(message, context = {})
      @context = context
      full_message = context.empty? ? message : "#{message} | Contexto: #{context.inspect}"
      super(full_message)
    end
  end

  ##
  # Lançada quando ocorrem inconsistências na ingestão, sanitização,
  # normalização ou particionamento dos dados do dataset da NBA.
  #
  class DataValidationError < Error; end

  ##
  # Lançada quando há incompatibilidade de dimensões entre matrizes e vetores,
  # como entradas que não coincidem com o número de neurônios da camada.
  #
  class DimensionMismatchError < Error; end

  ##
  # Lançada quando são detectados valores anômalos que violam a estabilidade
  # numérica do modelo, como NaN (Not a Number) ou Infinity.
  #
  class NumericalInstabilityError < Error; end

  ##
  # Lançada quando ocorre falha de leitura ou gravação de arquivos de dados,
  # modelos serializados ou relatórios em disco.
  #
  class FileIOError < Error; end
end

# Aliases de conveniência no escopo global para compatibilidade fluida
DataValidationError         = MLPEngine::DataValidationError
DimensionMismatchError      = MLPEngine::DimensionMismatchError
NumericalInstabilityError   = MLPEngine::NumericalInstabilityError
FileIOError                 = MLPEngine::FileIOError
