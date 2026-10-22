unless defined?(::Logger)
  stdlib_logger = Gem.find_files('logger.rb').find { |p| !p.include?('mlp_engine') } ||
                  $LOAD_PATH.reject { |p| p.to_s.include?('mlp_engine') }.map { |p| File.join(p, 'logger.rb') }.find { |f| File.file?(f) }
  require stdlib_logger if stdlib_logger
end

require 'fileutils'

module MLPEngine
  ##
  # Dispositivo de I/O composto para direcionar mensagens de log simultaneamente
  # para o console ($stdout) e para o arquivo físico de log em disco.
  #
  class MultiIO
    def initialize(*targets)
      @targets = targets
    end

    def write(*args)
      @targets.each { |t| t.write(*args) }
    end

    def close
      @targets.each { |t| t.close if t.respond_to?(:close) && t != $stdout && t != $stderr }
    end
  end

  ##
  # Gerenciador central de logs estruturados do motor MLP.
  # Utiliza o `Logger` nativo da Standard Library do Ruby com severidades INFO, WARN, ERROR e FATAL.
  #
  class AppLogger
    DEFAULT_LOG_PATH = File.expand_path('../../output/execution.log', __dir__)

    @instance = nil

    class << self
      ##
      # Retorna a instância compartilhada do Logger, inicializando-a se necessário.
      # @param log_file_path [String] Caminho para o arquivo de gravação de logs.
      # @return [Logger] Instância configurada do logger.
      #
      def instance(log_file_path = DEFAULT_LOG_PATH)
        @instance ||= create_logger(log_file_path)
      end

      ##
      # Redefine a instância do logger (útil para testes unitários ou ambientes isolados).
      #
      def reset!
        @instance&.close if @instance.respond_to?(:close)
        @instance = nil
      end

      ##
      # Cria um novo Logger gravando simultaneamente no console ($stdout) e no arquivo.
      #
      def create_logger(log_file_path)
        FileUtils.mkdir_p(File.dirname(log_file_path))
        file = File.open(log_file_path, 'a')
        file.sync = true

        multi_io = MultiIO.new($stdout, file)
        logger = ::Logger.new(multi_io)
        logger.level = ::Logger::INFO

        logger.formatter = proc do |severity, datetime, _progname, msg|
          formatted_time = datetime.strftime('%Y-%m-%d %H:%M:%S.%L')
          "[#{formatted_time}] [#{severity.ljust(5)}] #{msg}\n"
        end

        logger
      end

      # Métodos de delegação direta para conveniência
      def info(msg);  instance.info(msg); end
      def warn(msg);  instance.warn(msg); end
      def error(msg); instance.error(msg); end
      def fatal(msg); instance.fatal(msg); end
      def debug(msg); instance.debug(msg); end
    end
  end

  ##
  # Atalho para acessar o logger global da biblioteca.
  #
  def self.logger
    AppLogger.instance
  end
end
