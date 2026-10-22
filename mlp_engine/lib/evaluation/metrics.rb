# frozen_string_literal: true

require_relative 'confusion_matrix'

module MLPEngine
  module Evaluation
    ##
    # Cálculo manual de métricas de avaliação de desempenho para classificação binária.
    #
    # Implementa fórmulas primitivas protegidas contra divisão por zero:
    # 1. Acurácia = (TP + TN) / (TP + TN + FP + FN)
    # 2. Precisão = TP / (TP + FP)
    # 3. Recall (Sensibilidade) = TP / (TP + FN)
    # 4. F1-Score = 2 * (Precisão * Recall) / (Precisão + Recall)
    # 5. Especificidade = TN / (TN + FP)
    #
    class Metrics
      attr_reader :matrix, :accuracy, :precision, :recall, :f1_score, :specificity, :balanced_accuracy

      ##
      # Inicializa a partir de uma ConfusionMatrix existente ou computa uma nova.
      # @param matrix [ConfusionMatrix] Matriz de confusão calculada.
      #
      def initialize(matrix)
        @matrix = matrix
        compute_metrics!
      end

      ##
      # Calcula todas as métricas primitivas com proteção contra divisão por zero.
      #
      def compute_metrics!
        tp = @matrix.tp.to_f
        fp = @matrix.fp.to_f
        tn = @matrix.tn.to_f
        fn = @matrix.fn.to_f
        total = @matrix.total.to_f

        # 1. Acurácia
        @accuracy = total.positive? ? (tp + tn) / total : 0.0

        # 2. Precisão (Precision = TP / (TP + FP))
        prec_denom = tp + fp
        @precision = prec_denom.positive? ? tp / prec_denom : 0.0

        # 3. Revocação / Sensibilidade (Recall = TP / (TP + FN))
        rec_denom = tp + fn
        @recall = rec_denom.positive? ? tp / rec_denom : 0.0

        # 4. F1-Score: média harmônica entre precisão e revocação
        f1_denom = @precision + @recall
        @f1_score = f1_denom.positive? ? (2.0 * @precision * @recall) / f1_denom : 0.0

        # 5. Especificidade (TNR = TN / (TN + FP))
        spec_denom = tn + fp
        @specificity = spec_denom.positive? ? tn / spec_denom : 0.0

        # 6. Balanced Accuracy: média entre Recall e Especificidade
        @balanced_accuracy = (@recall + @specificity) / 2.0
      end

      ##
      # Atalho estático para calcular métricas diretamente a partir de vetores de predição e verdade.
      #
      def self.from_predictions(actuals, predictions, threshold = 0.5)
        mat = ConfusionMatrix.new(actuals, predictions, threshold)
        new(mat)
      end

      ##
      # Serializa métricas para dicionário Hash.
      #
      def to_h
        {
          threshold: @matrix.threshold,
          accuracy: @accuracy.round(6),
          precision: @precision.round(6),
          recall: @recall.round(6),
          f1_score: @f1_score.round(6),
          specificity: @specificity.round(6),
          balanced_accuracy: @balanced_accuracy.round(6),
          confusion_matrix: @matrix.to_h
        }
      end

      ##
      # Exibe um relatório consolidado com formatação de tabela no console.
      #
      def to_s
        <<~REPORT
          #{@matrix.to_ascii}
          --------------------------------------------------
            Acurácia:            #{sprintf('%6.2f%%', @accuracy * 100.0)}
            Precisão:            #{sprintf('%6.2f%%', @precision * 100.0)}
            Recall (Sensib.):    #{sprintf('%6.2f%%', @recall * 100.0)}
            F1-Score:            #{sprintf('%6.2f%%', @f1_score * 100.0)}
            Especificidade:      #{sprintf('%6.2f%%', @specificity * 100.0)}
            Balanced Accuracy:   #{sprintf('%6.2f%%', @balanced_accuracy * 100.0)}
          ==================================================
        REPORT
      end
    end
  end
end
