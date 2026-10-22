# frozen_string_literal: true

require_relative '../errors'

module MLPEngine
  module Evaluation
    ##
    # Matriz de Confusão Binária implementada artesanalmente em Ruby puro.
    #
    # Compara rótulos reais binários (y \in {0.0, 1.0}) com probabilidades preditas (\hat{y} \in (0, 1)),
    # dado um limiar de decisão \theta (threshold).
    #
    # Quadrantes:
    # - Verdadeiro Positivo (TP): y == 1 e \hat{y} >= threshold
    # - Falso Positivo (FP):      y == 0 e \hat{y} >= threshold (Erro Tipo I)
    # - Verdadeiro Negativo (TN): y == 0 e \hat{y} < threshold
    # - Falso Negativo (FN):      y == 1 e \hat{y} < threshold (Erro Tipo II)
    #
    class ConfusionMatrix
      attr_reader :tp, :fp, :tn, :fn, :threshold, :total

      ##
      # Constrói a matriz a partir de predições contínuas e rótulos reais.
      # @param actuals [Array<Numeric>] Rótulos verdadeiros (0.0 ou 1.0).
      # @param predictions [Array<Numeric>] Probabilidades previstas (\hat{y}).
      # @param threshold [Float] Limiar de corte (padrão: 0.5).
      #
      def initialize(actuals, predictions, threshold = 0.5)
        unless actuals.size == predictions.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos incompatíveis: actuals (#{actuals.size}) vs predictions (#{predictions.size}).",
            { actuals_size: actuals.size, predictions_size: predictions.size }
          )
        end

        @threshold = threshold.to_f
        @tp = 0
        @fp = 0
        @tn = 0
        @fn = 0
        @total = actuals.size

        compute!(actuals, predictions)
        validate_invariant!
      end

      ##
      # Realiza a contagem manual dos 4 quadrantes da matriz.
      #
      def compute!(actuals, predictions)
        actuals.zip(predictions).each do |y_true, y_pred|
          act_bin  = y_true.to_f >= 0.5 ? 1 : 0
          pred_bin = y_pred.to_f >= @threshold ? 1 : 0

          if act_bin == 1 && pred_bin == 1
            @tp += 1
          elsif act_bin == 0 && pred_bin == 1
            @fp += 1
          elsif act_bin == 0 && pred_bin == 0
            @tn += 1
          elsif act_bin == 1 && pred_bin == 0
            @fn += 1
          end
        end
      end

      ##
      # Validação defensiva: TP + FP + TN + FN == total.
      #
      def validate_invariant!
        sum = @tp + @fp + @tn + @fn
        unless sum == @total
          raise MLPEngine::NumericalInstabilityError.new(
            "Invariante da Matriz de Confusão violada: soma dos quadrantes (#{sum}) != total (#{total}).",
            { tp: @tp, fp: @fp, tn: @tn, fn: @fn, total: @total }
          )
        end
      end

      ##
      # Converte a matriz de confusão em um Hash para JSON ou serialização.
      #
      def to_h
        {
          tp: @tp,
          fp: @fp,
          tn: @tn,
          fn: @fn,
          threshold: @threshold,
          total: @total
        }
      end

      ##
      # Gera uma representação visual limpa em arte ASCII para exibição no terminal.
      #
      def to_ascii
        <<~ASCII
          ==================================================
                 MATRIZ DE CONFUSÃO (Threshold: #{sprintf('%.2f', @threshold)})
          ==================================================
                            Previsto: Good      Previsto: Bad
            Real: Good        TP = #{sprintf('%-6d', @tp)}       FN = #{sprintf('%-6d', @fn)}
            Real: Bad         FP = #{sprintf('%-6d', @fp)}       TN = #{sprintf('%-6d', @tn)}
          --------------------------------------------------
            Total de Amostras: #{@total}
          ==================================================
        ASCII
      end
    end
  end
end
