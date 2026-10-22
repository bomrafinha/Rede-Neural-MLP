# frozen_string_literal: true

require_relative 'confusion_matrix'
require_relative 'metrics'
require_relative '../logger'

module MLPEngine
  module Evaluation
    ##
    # Calibração e Sintonia Fina de Limiar de Decisão (Threshold Tuning).
    #
    # Por que calibrar o limiar?
    # Em problemas altamente desbalanceados (como a classificação de jogadores 'Good' na NBA,
    # onde apenas ~8.3% a 9.6% são positivos), o limiar padrão de 0.50 tende a ser excessivamente
    # conservador, resultando em muitos Falsos Negativos (baixo Recall).
    #
    # A calibração varre limiares \theta \in [0.05, 0.95] com passo de 0.05 e localiza
    # o limiar ótimo que maximiza a média harmônica F1-Score para a classe de interesse.
    #
    class ThresholdTuner
      attr_reader :results, :best_threshold, :best_metrics, :default_metrics

      ##
      # Executa a varredura e calibração de limiares.
      # @param actuals [Array<Numeric>] Rótulos verdadeiros.
      # @param predictions [Array<Numeric>] Probabilidades preditas contínuas.
      # @param start_th [Float] Limiar inicial (padrão: 0.05).
      # @param end_th [Float] Limiar final (padrão: 0.95).
      # @param step [Float] Incremento da varredura (padrão: 0.05).
      #
      def initialize(actuals, predictions, start_th: 0.05, end_th: 0.95, step: 0.05)
        @actuals = actuals
        @predictions = predictions
        @start_th = start_th
        @end_th = end_th
        @step = step

        @results = []
        @best_threshold = 0.5
        @best_metrics = nil
        @default_metrics = nil

        tune!
      end

      ##
      # Realiza a varredura completa por todos os limiares.
      #
      def tune!
        current_th = @start_th
        best_f1 = -1.0

        while current_th <= (@end_th + 1e-6)
          th_rounded = current_th.round(2)
          metrics = Metrics.from_predictions(@actuals, @predictions, th_rounded)

          res = {
            threshold: th_rounded,
            f1_score: metrics.f1_score,
            precision: metrics.precision,
            recall: metrics.recall,
            accuracy: metrics.accuracy,
            tp: metrics.matrix.tp,
            fp: metrics.matrix.fp,
            tn: metrics.matrix.tn,
            fn: metrics.matrix.fn
          }
          @results << res

          # Salva métricas do limiar padrão de 0.50
          @default_metrics = metrics if (th_rounded - 0.50).abs < 1e-4

          # Atualiza melhor limiar (critério: maior F1-Score; em caso de empate, maior recall)
          if metrics.f1_score > best_f1 || (metrics.f1_score == best_f1 && @best_metrics && metrics.recall > @best_metrics.recall)
            best_f1 = metrics.f1_score
            @best_threshold = th_rounded
            @best_metrics = metrics
          end

          current_th += @step
        end

        @default_metrics ||= Metrics.from_predictions(@actuals, @predictions, 0.50)

        MLPEngine.logger.info(
          "Calibração de Threshold concluída: Limiar Ótimo = #{@best_threshold} (F1: #{(@best_metrics.f1_score * 100).round(2)}%) " \
          "vs Limiar Padrão 0.50 (F1: #{(@default_metrics.f1_score * 100).round(2)}%)."
        )
      end

      ##
      # Tabela ASCII formatada da varredura de limiares.
      #
      def to_table
        lines = []
        lines << "=========================================================================="
        lines << "                 TABELA DE VARREDURA DE LIMIARES (THRESHOLD)"
        lines << "=========================================================================="
        lines << " Limiar | Acurácia | Precisão |  Recall  | F1-Score |   TP   FP   TN   FN  "
        lines << "--------------------------------------------------------------------------"

        @results.each do |r|
          marker = (r[:threshold] == @best_threshold) ? " <-- ÓTIMO" : ""
          lines << sprintf(
            "  %4.2f  |  %6.2f%% |  %6.2f%% |  %6.2f%% |  %6.2f%% |  %3d  %3d  %3d  %3d%s",
            r[:threshold],
            r[:accuracy] * 100.0,
            r[:precision] * 100.0,
            r[:recall] * 100.0,
            r[:f1_score] * 100.0,
            r[:tp], r[:fp], r[:tn], r[:fn],
            marker
          )
        end

        lines << "=========================================================================="
        lines.join("\n")
      end
    end
  end
end
