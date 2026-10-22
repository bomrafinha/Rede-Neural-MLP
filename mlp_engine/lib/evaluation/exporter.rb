# frozen_string_literal: true

require 'csv'
require 'json'
require 'fileutils'
require_relative '../errors'
require_relative '../logger'

module MLPEngine
  module Evaluation
    ##
    # Responsável pela exportação padronizada dos artefatos de saída do modelo para a pasta output/.
    #
    # Arquivos Gerados:
    # 1. output/historico_treinamento.csv:
    #    epoch,train_loss,val_loss,train_acc,val_acc
    # 2. output/metricas_finais.json:
    #    Métricas globais, matriz de confusão e hiperparâmetros do treinamento.
    # 3. output/predicoes_jogadores.csv:
    #    Player,Tm,Pos,PTS,MP,Real_Performance,Predicted_Probability,Predicted_Class,Correct
    # 4. output/modelo_treinado.json:
    #    Topologia, matrizes sinápticas completas e limites do normalizador Min-Max.
    #
    class Exporter
      DEFAULT_OUTPUT_DIR = File.expand_path('../../../output', __dir__)

      attr_reader :output_dir

      def initialize(output_dir = DEFAULT_OUTPUT_DIR)
        @output_dir = output_dir
        FileUtils.mkdir_p(@output_dir)
      end

      ##
      # Exporta o histórico época-a-época de treinamento para CSV.
      # @param history [Hash] Dicionário contendo arrays :epochs, :train_loss, :val_loss, :train_acc, :val_acc.
      # @param filename [String] Nome do arquivo CSV (padrão: historico_treinamento.csv).
      # @return [String] Caminho completo do arquivo exportado.
      #
      def export_training_history(history, filename = 'historico_treinamento.csv')
        filepath = File.join(@output_dir, filename)

        CSV.open(filepath, 'w', write_headers: true, headers: %w[epoch train_loss val_loss train_acc val_acc]) do |csv|
          epochs_count = history[:epochs].size
          epochs_count.times do |i|
            csv << [
              history[:epochs][i],
              history[:train_loss][i].round(6),
              history[:val_loss][i].round(6),
              (history[:train_acc][i] * 100.0).round(2),
              (history[:val_acc][i] * 100.0).round(2)
            ]
          end
        end

        MLPEngine.logger.info("Histórico de treinamento exportado para: #{filepath}")
        filepath
      end

      ##
      # Exporta as métricas finais, matriz de confusão e hiperparâmetros em formato JSON legível.
      # @param metrics [Metrics] Instância calculada de métricas.
      # @param hyperparameters [Hash] Parâmetros de treino (epochs, lr, topology, loss, seed).
      # @param filename [String] Nome do arquivo JSON.
      # @return [String] Caminho do arquivo exportado.
      #
      def export_final_metrics(metrics, hyperparameters = {}, filename = 'metricas_finais.json')
        filepath = File.join(@output_dir, filename)

        payload = {
          metadata: {
            generated_at: Time.now.utc.iso8601,
            engine_version: MLPEngine::VERSION
          },
          hyperparameters: hyperparameters,
          confusion_matrix: {
            tp: metrics.matrix.tp,
            fp: metrics.matrix.fp,
            tn: metrics.matrix.tn,
            fn: metrics.matrix.fn,
            total: metrics.matrix.total
          },
          metrics: {
            threshold: metrics.matrix.threshold,
            accuracy: metrics.accuracy.round(6),
            precision: metrics.precision.round(6),
            recall: metrics.recall.round(6),
            f1_score: metrics.f1_score.round(6),
            specificity: metrics.specificity.round(6),
            balanced_accuracy: metrics.balanced_accuracy.round(6)
          }
        }

        File.write(filepath, JSON.pretty_generate(payload))
        MLPEngine.logger.info("Métricas finais exportadas para: #{filepath}")
        filepath
      end

      ##
      # Exporta a tabela com as previsões detalhadas de cada jogador para CSV.
      # @param metadata [Array<Hash>] Metadados de cada jogador (Player, Tm, Pos, PTS, MP).
      # @param actuals [Array<Numeric>] Rótulos reais binários.
      # @param predictions [Array<Numeric>] Probabilidades contínuas \hat{y}.
      # @param threshold [Float] Limiar de decisão para classificação binária.
      # @param filename [String] Nome do arquivo CSV.
      # @return [String] Caminho do arquivo exportado.
      #
      def export_player_predictions(metadata, actuals, predictions, threshold = 0.5, filename = 'predicoes_jogadores.csv')
        filepath = File.join(@output_dir, filename)

        headers = %w[Player Tm Pos PTS MP Real_Performance Predicted_Probability Predicted_Class Correct]

        CSV.open(filepath, 'w', write_headers: true, headers: headers) do |csv|
          metadata.each_with_index do |meta, idx|
            prob = predictions[idx].to_f
            pred_class = prob >= threshold ? 'Good' : 'Bad'
            act_class  = actuals[idx].to_f >= 0.5 ? 'Good' : 'Bad'
            is_correct = pred_class == act_class ? 'true' : 'false'

            csv << [
              meta[:player] || 'Desconhecido',
              meta[:team]   || 'N/A',
              meta[:pos]    || 'N/A',
              meta[:pts]    || 0.0,
              meta[:mp]     || 0.0,
              act_class,
              prob.round(4),
              pred_class,
              is_correct
            ]
          end
        end

        MLPEngine.logger.info("Predições detalhadas de jogadores exportadas para: #{filepath}")
        filepath
      end
    end
  end
end
