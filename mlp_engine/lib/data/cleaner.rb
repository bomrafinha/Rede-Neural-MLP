# frozen_string_literal: true

require 'csv'
require_relative '../errors'
require_relative '../logger'

module MLPEngine
  module Data
    ##
    # Responsável pela ingestão, sanitização e higienização do dataset da NBA (dataset.csv).
    #
    # Principais atribuições:
    # 1. Leitura segura com encoding UTF-8 forçado e validação de existência do arquivo.
    # 2. Descarte de colunas duplicadas ou com formatação brasileira (ex: FG%.1 com vírgula).
    # 3. Eliminação de registros espúrios ou nulos (linha 218) e segregação de registros sem target (linha 462).
    # 4. Resolução de transferências de equipe (retenção de Tm == 'TOT' para atletas multi-equipes) para evitar data leakage.
    # 5. Imputação contextual de porcentagens (FT%, 3P%, 2P%, FG%, eFG%) quando tentativas são iguais a zero.
    #
    class Cleaner
      DEFAULT_DATASET_PATH = File.expand_path('../../../documentation/dataset.csv', __dir__)

      attr_reader :raw_headers, :unlabeled_records, :log_messages

      def initialize(dataset_path = DEFAULT_DATASET_PATH)
        @dataset_path = dataset_path
        @unlabeled_records = []
      end

      ##
      # Executa o pipeline de limpeza completo e retorna os dados higienizados.
      # @param filter_tot [Boolean] Se verdadeiro, filtra jogadores transferidos mantendo apenas Tm == 'TOT'.
      # @return [Array<Hash>] Lista de registros higienizados e validados.
      #
      def process(filter_tot: true)
        rows = load_csv
        rows = sanitize_headers_and_columns(rows)
        rows = filter_corrupted_and_unlabeled(rows)
        rows = resolve_team_transfers(rows) if filter_tot
        impute_and_validate_numerical_fields(rows)
      end

      ##
      # Lê o arquivo CSV com encoding UTF-8 forçado e tratamento rigoroso de exceções.
      # @return [Array<CSV::Row>] Linhas brutas do arquivo CSV.
      #
      def load_csv
        unless File.exist?(@dataset_path)
          raise MLPEngine::FileIOError.new(
            "Arquivo de dataset não encontrado no caminho especificado.",
            { path: @dataset_path }
          )
        end

        MLPEngine.logger.info("Carregando dataset a partir de: #{@dataset_path}")
        begin
          table = CSV.read(@dataset_path, headers: true, encoding: 'bom|utf-8')
          @raw_headers = table.headers.map { |h| h.to_s.strip }
          table.by_row!
        rescue StandardError => e
          raise MLPEngine::FileIOError.new("Erro ao ler arquivo CSV: #{e.message}", { path: @dataset_path })
        end
      end

      ##
      # Sanitiza os cabeçalhos das colunas e descarta a coluna duplicada `FG%.1` em formato brasileiro.
      # @param rows [Array<CSV::Row>] Linhas brutas.
      # @return [Array<Hash>] Linhas convertidas em Hashes com chaves limpas.
      #
      def sanitize_headers_and_columns(rows)
        rows.map do |row|
          clean_hash = {}
          row.each do |key, val|
            next if key.nil?
            stripped_key = key.to_s.strip
            # Descartar coluna duplicada com formato brasileiro de vírgula
            next if stripped_key == 'FG%.1'

            clean_hash[stripped_key] = val.nil? ? nil : val.to_s.strip
          end
          clean_hash
        end
      end

      ##
      # Filtra linhas nulas (ex: linha 218) e segrega registros sem target rotulado (ex: linha 462).
      # @param records [Array<Hash>] Registros brutos.
      # @return [Array<Hash>] Registros rotulados prontos para modelagem.
      #
      def filter_corrupted_and_unlabeled(records)
        labeled = []
        records.each do |rec|
          player = rec['Player']
          perf   = rec['Performance']

          # Registro inteiramente corrompido / nulo (ex: linha 218)
          if player.nil? || player.empty?
            MLPEngine.logger.info("Descartando registro nulo corrompido.")
            next
          end

          # Registro sem rótulo de classe (ex: Kristaps Porziņģis na linha 462)
          if perf.nil? || perf.empty?
            MLPEngine.logger.info("Armazenando registro sem rótulo de desempenho para inferência qualitativa: #{player}")
            @unlabeled_records << rec
            next
          end

          labeled << rec
        end
        labeled
      end

      ##
      # Resolve o problema de transferência de jogadores no meio da temporada para prevenir data leakage.
      # Para atletas com mais de uma linha, preserva exclusivamente a linha com Tm == 'TOT'.
      # Para atletas de equipe única, preserva sua respectiva linha.
      # @param records [Array<Hash>] Registros a deduplicar.
      # @return [Array<Hash>] Registros consolidados (1 linha por atleta).
      #
      def resolve_team_transfers(records)
        grouped = records.group_by { |r| r['Player'] }
        consolidated = []

        grouped.each do |player, player_records|
          if player_records.size == 1
            consolidated << player_records.first
          else
            tot_row = player_records.find { |r| r['Tm'] == 'TOT' }
            if tot_row
              consolidated << tot_row
            else
              MLPEngine.logger.warn("Jogador #{player} possui #{player_records.size} registros mas nenhum com Tm == 'TOT'. Mantendo o primeiro.")
              consolidated << player_records.first
            end
          end
        end

        MLPEngine.logger.info("Resolução de transferências concluída. #{records.size} registros consolidados em #{consolidated.size} atletas únicos.")
        consolidated
      end

      ##
      # Realiza a imputação matemática em colunas com divisões por zero e validação estrita.
      # Se tentativas (FTA, 3PA, 2PA, FGA) forem zero, a porcentagem resultante é imputada como 0.0.
      # @param records [Array<Hash>] Registros a imputar.
      # @return [Array<Hash>] Registros com valores numéricos devidamente convertidos para Float.
      #
      def impute_and_validate_numerical_fields(records)
        stat_columns = %w[
          Age G GS MP FG FGA FG% 3P 3PA 3P% 2P 2PA 2P% eFG%
          FT FTA FT% ORB DRB TRB AST STL BLK TOV PF PTS
        ]

        records.map do |row|
          clean_row = row.dup

          # Imputações contextuais para porcentagens com tentativas nulas ou zero
          clean_row['FT%']  = '0.0' if clean_row['FT%'].nil?  || clean_row['FTA'].to_f.zero?
          clean_row['3P%']  = '0.0' if clean_row['3P%'].nil?  || clean_row['3PA'].to_f.zero?
          clean_row['2P%']  = '0.0' if clean_row['2P%'].nil?  || clean_row['2PA'].to_f.zero?
          clean_row['FG%']  = '0.0' if clean_row['FG%'].nil?  || clean_row['FGA'].to_f.zero?
          clean_row['eFG%'] = '0.0' if clean_row['eFG%'].nil? || clean_row['FGA'].to_f.zero?

          # Validação e conversão das colunas estatísticas para Float
          stat_columns.each do |col|
            val_str = clean_row[col]
            if val_str.nil? || val_str.empty?
              raise MLPEngine::DataValidationError.new(
                "Valor nulo ou vazio não esperado na coluna #{col} do jogador #{clean_row['Player']}.",
                { player: clean_row['Player'], column: col }
              )
            end

            # Substitui vírgula por ponto caso ainda reste algum caso isolado
            float_val = Float(val_str.tr(',', '.'))
            if float_val.nan? || float_val.infinite?
              raise MLPEngine::NumericalInstabilityError.new(
                "Valor numérico inválido (NaN ou Infinito) na coluna #{col} do jogador #{clean_row['Player']}.",
                { player: clean_row['Player'], column: col, value: float_val }
              )
            end

            clean_row[col] = float_val
          end

          clean_row
        end
      end
    end
  end
end
