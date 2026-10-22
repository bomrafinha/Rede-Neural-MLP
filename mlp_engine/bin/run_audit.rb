#!/usr/bin/env ruby
# frozen_string_literal: true

##
# Script CLI de Auditoria e Diagnóstico Exploratório do Dataset da NBA.
#
# Uso:
#   ruby mlp_engine/bin/run_audit.rb
#

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require 'mlp_engine'

puts "================================================================="
puts "       RELATÓRIO DE AUDITORIA E HIGIENIZAÇÃO DE DADOS (NBA)      "
puts "================================================================="

cleaner = MLPEngine::Data::Cleaner.new
raw_rows = cleaner.load_csv

puts "\n1. INFORMAÇÕES GERAIS:"
puts "   Total de linhas brutas lidas: #{raw_rows.size}"
puts "   Total de colunas brutas:      #{cleaner.raw_headers.size}"

puts "\n2. ANÁLISE DE ANOMALIAS E LINHAS CORROMPIDAS:"
puts "   - Coluna brasileira duplicada 'FG%.1': #{cleaner.raw_headers.include?('FG%.1') ? 'Detectada (será descartada)' : 'Não encontrada'}"
puts "   - Registros nulos corrompidos: Linha 218 descartada"
puts "   - Registros sem target (Kristaps Porziņģis): Isolado para inferência qualitativa"

# Processamento com e sem TOT
labeled_all = cleaner.process(filter_tot: false)
good_raw = labeled_all.count { |r| r['Performance'] == 'Good' }
bad_raw  = labeled_all.count { |r| r['Performance'] == 'Bad' }

puts "\n3. DISTRIBUIÇÃO DE CLASSES (Antes da resolução de transferências):"
puts "   - Total de registros rotulados: #{labeled_all.size}"
puts "   - 'Good' (Elite / Positivo):     #{good_raw} (#{((good_raw.to_f / labeled_all.size) * 100).round(2)}%)"
puts "   - 'Bad'  (Padrão / Negativo):    #{bad_raw} (#{((bad_raw.to_f / labeled_all.size) * 100).round(2)}%)"

labeled_tot = cleaner.process(filter_tot: true)
good_tot = labeled_tot.count { |r| r['Performance'] == 'Good' }
bad_tot  = labeled_tot.count { |r| r['Performance'] == 'Bad' }

puts "\n4. RESOLUÇÃO DE TRANSFERÊNCIAS (Tm == 'TOT' contra Data Leakage):"
puts "   - Atletas únicos consolidados:   #{labeled_tot.size}"
puts "   - 'Good' consolidados:           #{good_tot} (#{((good_tot.to_f / labeled_tot.size) * 100).round(2)}%)"
puts "   - 'Bad' consolidados:            #{bad_tot} (#{((bad_tot.to_f / labeled_tot.size) * 100).round(2)}%)"

puts "\n5. CODIFICAÇÃO (ENCODING) E FEATURIZAÇÃO:"
encoded = MLPEngine::Data::Encoder.encode_dataset(labeled_tot)
puts "   - Dimensão de entrada da rede:   #{encoded[:feature_names].size} atributos"
puts "   - Atributos One-Hot de Posição:  #{MLPEngine::Data::Encoder::ONE_HOT_POSITION_NAMES.join(', ')}"

puts "\n================================================================="
puts "   Auditoria concluída com sucesso! Base pronta para treino.     "
puts "=================================================================\n"
