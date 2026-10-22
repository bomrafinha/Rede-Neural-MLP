# frozen_string_literal: true

require_relative '../errors'

module MLPEngine
  module Data
    ##
    # Responsável pela normalização Min-Max dos atributos de entrada.
    #
    # Fórmula Matemática:
    #   x' = (x - x_min) / (x_max - x_min)
    #
    # Regra de Ouro da Ciência de Dados:
    # O cálculo dos parâmetros x_min e x_max (método `fit`) DEVE ser executado
    # estritamente sobre os dados de TREINO. O conjunto de TESTE deve ser transformado
    # utilizando os mesmos parâmetros aprendidos no treino para evitar vazamento
    # de informação do futuro (Data Leakage).
    #
    # Tratamento de Coluna Constante:
    # Se x_max == x_min (variação zero), a escala é fixada em 0.0 para prevenir divisão por zero.
    #
    class Normalizer
      attr_reader :min_values, :max_values, :feature_count

      def initialize
        @min_values = nil
        @max_values = nil
        @feature_count = nil
      end

      ##
      # Ajusta (fit) os limites de mínimo e máximo a partir de uma matriz de treino.
      # @param matrix [Array<Array<Float>>] Matriz de amostras de treino (N linhas por D colunas).
      # @return [Normalizer] O próprio objeto ajustado.
      #
      def fit(matrix)
        if matrix.nil? || matrix.empty?
          raise MLPEngine::DataValidationError.new("A matriz fornecida para ajuste do Normalizer está vazia.")
        end

        @feature_count = matrix.first.size
        @min_values = Array.new(@feature_count, Float::INFINITY)
        @max_values = Array.new(@feature_count, -Float::INFINITY)

        matrix.each_with_index do |row, row_idx|
          unless row.size == @feature_count
            raise MLPEngine::DimensionMismatchError.new(
              "Linha #{row_idx} tem dimensão #{row.size}, esperada dimensão #{@feature_count}.",
              { row_index: row_idx, expected: @feature_count, got: row.size }
            )
          end

          row.each_with_index do |val, col_idx|
            float_val = val.to_f
            if float_val.nan? || float_val.infinite?
              raise MLPEngine::NumericalInstabilityError.new(
                "Valor não finito na linha #{row_idx}, coluna #{col_idx}: #{val}",
                { row: row_idx, col: col_idx, value: val }
              )
            end

            @min_values[col_idx] = float_val if float_val < @min_values[col_idx]
            @max_values[col_idx] = float_val if float_val > @max_values[col_idx]
          end
        end

        self
      end

      ##
      # Aplica a transformação Min-Max em uma matriz de atributos.
      # @param matrix [Array<Array<Float>>] Matriz a ser transformada.
      # @return [Array<Array<Float>>] Matriz com valores no intervalo [0.0, 1.0].
      #
      def transform(matrix)
        unless fitted?
          raise MLPEngine::DataValidationError.new("Normalizer precisa ser ajustado (fit) antes de chamar transform.")
        end

        matrix.map.with_index do |row, row_idx|
          unless row.size == @feature_count
            raise MLPEngine::DimensionMismatchError.new(
              "Dimensão inconsistente na transformação da linha #{row_idx}.",
              { expected: @feature_count, got: row.size }
            )
          end

          row.map.with_index do |val, col_idx|
            x_min = @min_values[col_idx]
            x_max = @max_values[col_idx]
            range = x_max - x_min

            # Se a coluna for constante, fixa em 0.0
            if range.abs < 1e-15
              0.0
            else
              scaled = (val.to_f - x_min) / range
              # Clamping para manter estritamente entre [0.0, 1.0] contra ruídos de ponto flutuante
              [[scaled, 0.0].max, 1.0].min
            end
          end
        end
      end

      ##
      # Atalho conveniente para ajustar e transformar a matriz de treino em um único passo.
      #
      def fit_transform(matrix)
        fit(matrix)
        transform(matrix)
      end

      ##
      # Desfaz a normalização retornando os valores às suas grandezas originais.
      # Fórmula: x = x' * (x_max - x_min) + x_min
      # @param normalized_matrix [Array<Array<Float>>] Matriz com valores normalizados.
      # @return [Array<Array<Float>>] Matriz desnormalizada.
      #
      def inverse_transform(normalized_matrix)
        unless fitted?
          raise MLPEngine::DataValidationError.new("Normalizer precisa ser ajustado (fit) antes de chamar inverse_transform.")
        end

        normalized_matrix.map do |row|
          row.map.with_index do |norm_val, col_idx|
            x_min = @min_values[col_idx]
            x_max = @max_values[col_idx]
            range = x_max - x_min

            if range.abs < 1e-15
              x_min
            else
              (norm_val.to_f * range) + x_min
            end
          end
        end
      end

      ##
      # Serializa os parâmetros de normalização em um Hash para posterior persistência em JSON.
      #
      def to_h
        {
          feature_count: @feature_count,
          min_values: @min_values,
          max_values: @max_values
        }
      end

      ##
      # Reconstrói um Normalizer previamente ajustado a partir de um Hash.
      #
      def self.from_h(hash)
        normalizer = new
        normalizer.instance_variable_set(:@feature_count, hash[:feature_count] || hash['feature_count'])
        normalizer.instance_variable_set(:@min_values, (hash[:min_values] || hash['min_values']).map(&:to_f))
        normalizer.instance_variable_set(:@max_values, (hash[:max_values] || hash['max_values']).map(&:to_f))
        normalizer
      end

      ##
      # Verifica se o normalizador já possui seus parâmetros computados.
      #
      def fitted?
        !@min_values.nil? && !@max_values.nil?
      end
    end
  end
end
