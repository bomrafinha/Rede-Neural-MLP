#!/usr/bin/env ruby
# frozen_string_literal: true

##
# Script CLI de Avaliação e Inspeção de Resultados.
#
# Uso:
#   ruby mlp_engine/bin/evaluate.rb
#

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require 'json'
require 'csv'
require 'mlp_engine'

output_dir = File.expand_path('../../output', __dir__)
metrics_file = File.join(output_dir, 'metricas_finais.json')
predictions_file = File.join(output_dir, 'predicoes_jogadores.csv')

unless File.exist?(metrics_file) && File.exist?(predictions_file)
  puts "Arquivos de resultado não encontrados em #{output_dir}."
  puts "Execute primeiro o treinamento via: ruby mlp_engine/bin/train.rb"
  exit(1)
end

metrics_data = JSON.parse(File.read(metrics_file))
preds_rows   = CSV.read(predictions_file, headers: true)

puts "=================================================================="
puts "         RELATÓRIO CONSOLIDADO DE AVALIAÇÃO DO MODELO MLP         "
puts "=================================================================="

hp = metrics_data['hyperparameters'] || {}
puts "\n1. HIPERPARÂMETROS UTILIZADOS:"
puts "   - Topologia:        #{hp['topology'] ? hp['topology'].join(' -> ') : 'N/A'}"
puts "   - Épocas treinadas: #{hp['epochs']}"
puts "   - Taxa inicial:     #{hp['learning_rate']}"
puts "   - Função de perda:  #{hp['loss_function']}"
puts "   - Semente (Seed):   #{hp['seed']}"

cm = metrics_data['confusion_matrix'] || {}
m  = metrics_data['metrics'] || {}

puts "\n2. MATRIZ DE CONFUSÃO (Threshold Calibrado: #{m['threshold']}):"
puts "   --------------------------------------------------------------"
puts "                     Previsto: Good (1)     Previsto: Bad (0)"
puts "     Real: Good (1)      TP = #{sprintf('%-4d', cm['tp'])}              FN = #{sprintf('%-4d', cm['fn'])}"
puts "     Real: Bad  (0)      FP = #{sprintf('%-4d', cm['fp'])}              TN = #{sprintf('%-4d', cm['tn'])}"
puts "   --------------------------------------------------------------"
puts "     Total de Amostras de Teste: #{cm['total']}"

puts "\n3. MÉTRICAS DETALHADAS DE DESEMPENHO:"
puts "   - Acurácia:             #{sprintf('%6.2f%%', m['accuracy'] * 100.0)}"
puts "   - Precisão (Precision): #{sprintf('%6.2f%%', m['precision'] * 100.0)}"
puts "   - Revocação (Recall):   #{sprintf('%6.2f%%', m['recall'] * 100.0)}"
puts "   - F1-Score:             #{sprintf('%6.2f%%', m['f1_score'] * 100.0)}"
puts "   - Especificidade:       #{sprintf('%6.2f%%', m['specificity'] * 100.0)}"
puts "   - Balanced Accuracy:    #{sprintf('%6.2f%%', m['balanced_accuracy'] * 100.0)}"

puts "\n4. DESTAQUES DE JOGADORES NO CONJUNTO DE TESTE:"
puts "   [Verdadeiros Positivos (Estrelas detectadas como Good)]:"
good_tps = preds_rows.select { |r| r['Real_Performance'] == 'Good' && r['Predicted_Class'] == 'Good' }
good_tps.first(5).each do |r|
  puts "   * #{r['Player']} (#{r['Tm']}, #{r['Pos']}) - PTS: #{r['PTS']}, MP: #{r['MP']} | Prob: #{(r['Predicted_Probability'].to_f * 100).round(1)}%"
end

puts "\n   [Falsos Negativos (Casos limítrofes não detectados)]:"
fns = preds_rows.select { |r| r['Real_Performance'] == 'Good' && r['Predicted_Class'] == 'Bad' }
if fns.empty?
  puts "   * Nenhum Falso Negativo! 100% de Recall atingido."
else
  fns.each do |r|
    puts "   * #{r['Player']} (#{r['Tm']}, #{r['Pos']}) - PTS: #{r['PTS']}, MP: #{r['MP']} | Prob: #{(r['Predicted_Probability'].to_f * 100).round(1)}%"
  end
end

puts "\n=================================================================="
