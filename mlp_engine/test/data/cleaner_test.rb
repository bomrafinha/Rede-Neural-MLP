# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/data/cleaner'

puts "\n[Iniciando Testes: Cleaner - Pipeline de Dados NBA]"

cleaner = MLPEngine::Data::Cleaner.new

# 1. Teste de processamento sem filtro TOT
records_all = cleaner.process(filter_tot: false)
TestHelper.assert_equal(622, records_all.size, "Deve haver exatamente 622 registros rotulados sem filtro TOT")

good_count = records_all.count { |r| r['Performance'] == 'Good' }
bad_count  = records_all.count { |r| r['Performance'] == 'Bad' }
TestHelper.assert_equal(52, good_count, "Deve haver exatamente 52 registros Good")
TestHelper.assert_equal(570, bad_count, "Deve haver exatamente 570 registros Bad")

# 2. Teste do descarte de FG%.1
records_all.each do |r|
  TestHelper.assert(!r.key?('FG%.1'), "A coluna duplicada FG%.1 não deve constar no dataset sanitizado")
end

# 3. Teste de isolamento de registros não rotulados (Kristaps Porziņģis)
TestHelper.assert_equal(1, cleaner.unlabeled_records.size, "Deve haver exatamente 1 registro sem target isolado")
TestHelper.assert(cleaner.unlabeled_records.first['Player'].include?('Porzi'), "O registro não rotulado deve ser o de Kristaps Porziņģis")

# 4. Teste de processamento com filtro TOT (1 linha por atleta transferido)
records_tot = cleaner.process(filter_tot: true)
player_counts = Hash.new(0)
records_tot.each { |r| player_counts[r['Player']] += 1 }
all_single = player_counts.values.all? { |c| c == 1 }
TestHelper.assert(all_single, "Cada jogador deve possuir rigorosamente 1 única linha após a resolução de transferências")
TestHelper.assert_equal(508, records_tot.size, "Total de atletas únicos rotulados deve ser 508")

# 5. Teste de imputação de nulos em porcentagens
records_tot.each do |r|
  %w[FT% 3P% 2P% FG% eFG%].each do |pct_col|
    val = r[pct_col]
    TestHelper.assert(!val.nil?, "A coluna #{pct_col} não pode conter nil")
    TestHelper.assert(val.is_a?(Float), "A coluna #{pct_col} deve ser convertida para Float")
    TestHelper.assert(!val.nan? && !val.infinite?, "A coluna #{pct_col} deve ser um número finito")
  end
end

TestHelper.runner.summary || exit(1)
