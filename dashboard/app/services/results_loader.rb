# frozen_string_literal: true

require 'csv'
require 'json'
require 'digest/md5'

##
# Serviço responsável por ler e estruturar os dados exportados pelo motor MLP
# na pasta compartilhada ../output/.
#
class ResultsLoader
  OUTPUT_DIR = File.expand_path('../output', Rails.root)

  class << self
    def output_dir
      OUTPUT_DIR
    end

    ##
    # Retorna uma assinatura de modificação (hash MD5 dos mtimes e tamanhos)
    # para permitir que o File Observer detecte alterações em tempo real.
    #
    def signature
      files = %w[historico_treinamento.csv metricas_finais.json predicoes_jogadores.csv execution.log]
      data = files.map do |f|
        p = File.join(OUTPUT_DIR, f)
        File.exist?(p) ? "#{f}:#{File.mtime(p).to_i}:#{File.size(p)}" : "#{f}:none"
      end.join('|')
      Digest::MD5.hexdigest(data)
    end

    ##
    # Carrega as métricas finais salvas em output/metricas_finais.json.
    #
    def load_metrics
      path = File.join(OUTPUT_DIR, 'metricas_finais.json')
      return default_metrics unless File.exist?(path)

      begin
        JSON.parse(File.read(path))
      rescue StandardError => e
        Rails.logger.error("Erro ao carregar metricas_finais.json: #{e.message}")
        default_metrics
      end
    end

    ##
    # Carrega o histórico de treino de output/historico_treinamento.csv.
    #
    def load_history
      path = File.join(OUTPUT_DIR, 'historico_treinamento.csv')
      return [] unless File.exist?(path)

      history = []
      begin
        CSV.foreach(path, headers: true) do |row|
          history << {
            epoch: row['epoch'].to_i,
            train_loss: row['train_loss'].to_f,
            val_loss: row['val_loss'].to_f,
            train_acc: row['train_acc'].to_f,
            val_acc: row['val_acc'].to_f
          }
        end
      rescue StandardError => e
        Rails.logger.error("Erro ao carregar historico_treinamento.csv: #{e.message}")
      end
      history
    end

    ##
    # Carrega as predições detalhadas de output/predicoes_jogadores.csv.
    #
    def load_predictions
      path = File.join(OUTPUT_DIR, 'predicoes_jogadores.csv')
      return [] unless File.exist?(path)

      predictions = []
      begin
        CSV.foreach(path, headers: true) do |row|
          predictions << {
            player: row['Player'],
            team: row['Tm'],
            pos: row['Pos'],
            pts: row['PTS'].to_f,
            mp: row['MP'].to_f,
            real_performance: row['Real_Performance'],
            predicted_prob: row['Predicted_Probability'].to_f,
            predicted_class: row['Predicted_Class'],
            correct: row['Correct'] == 'true'
          }
        end
      rescue StandardError => e
        Rails.logger.error("Erro ao carregar predicoes_jogadores.csv: #{e.message}")
      end
      predictions
    end

    ##
    # Carrega as últimas linhas do log de execução em output/execution.log.
    #
    def load_logs(max_lines = 100)
      path = File.join(OUTPUT_DIR, 'execution.log')
      return [] unless File.exist?(path)

      begin
        lines = File.readlines(path)
        lines.last(max_lines).map(&:chomp)
      rescue StandardError => e
        Rails.logger.error("Erro ao carregar execution.log: #{e.message}")
        []
      end
    end

    ##
    # Recalcula dinamicamente a matriz de confusão e métricas a partir das predições
    # para qualquer valor arbitrário de threshold fornecido pela interface.
    #
    def recalculate_for_threshold(threshold)
      preds = load_predictions
      return default_metrics[:metrics] if preds.empty?

      th = threshold.to_f
      tp = 0
      fp = 0
      tn = 0
      fn = 0

      preds.each do |p|
        act_pos  = p[:real_performance] == 'Good'
        pred_pos = p[:predicted_prob] >= th

        if act_pos && pred_pos      then tp += 1
        elsif !act_pos && pred_pos then fp += 1
        elsif !act_pos && !pred_pos then tn += 1
        elsif act_pos && !pred_pos then fn += 1
        end
      end

      total = tp + fp + tn + fn
      acc = total.positive? ? (tp + tn).to_f / total : 0.0
      prec = (tp + fp).positive? ? tp.to_f / (tp + fp) : 0.0
      rec = (tp + fn).positive? ? tp.to_f / (tp + fn) : 0.0
      f1 = (prec + rec).positive? ? (2.0 * prec * rec) / (prec + rec) : 0.0
      spec = (tn + fp).positive? ? tn.to_f / (tn + fp) : 0.0

      {
        threshold: th,
        accuracy: (acc * 100.0).round(2),
        precision: (prec * 100.0).round(2),
        recall: (rec * 100.0).round(2),
        f1_score: (f1 * 100.0).round(2),
        specificity: (spec * 100.0).round(2),
        tp: tp,
        fp: fp,
        tn: tn,
        fn: fn,
        total: total
      }
    end

    private

    def default_metrics
      {
        'metrics' => {
          'accuracy' => 0.0,
          'precision' => 0.0,
          'recall' => 0.0,
          'f1_score' => 0.0,
          'specificity' => 0.0,
          'threshold' => 0.5
        },
        'confusion_matrix' => {
          'tp' => 0, 'fp' => 0, 'tn' => 0, 'fn' => 0, 'total' => 0
        },
        'hyperparameters' => {}
      }
    end
  end
end
