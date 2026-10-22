# frozen_string_literal: true

require_relative '../errors'

module MLPEngine
  module Data
    ##
    # Responsável pela codificação (Encoding) de variáveis categóricas e extração
    # de matrizes de features, vetores alvos e metadados descritivos dos jogadores.
    #
    # Regras de Codificação:
    # 1. Target (Performance):
    #    - 'Good' -> 1.0 (Classe positiva minoritária, alta performance)
    #    - 'Bad'  -> 0.0 (Classe negativa majoritária, desempenho padrão/rotação)
    # 2. Posição (Pos):
    #    - One-Hot Encoding manual em 5 dimensões ortogonais: Pos_PG, Pos_SG, Pos_SF, Pos_PF, Pos_C.
    #    - Para posições híbridas (ex: 'SF-SG', 'PF-SF', 'SG-PG'), extrai a posição primária (antes do hífen).
    # 3. Metadados descritivos:
    #    - 'Player' e 'Tm' são preservados em estrutura auxiliar para rastreabilidade e auditoria,
    #      sendo rigorosamente excluídos da matriz numérica de entrada da rede neural.
    #
    class Encoder
      CANONICAL_POSITIONS = %w[PG SG SF PF C].freeze

      NUMERICAL_FEATURE_NAMES = %w[
        Age G GS MP FG FGA FG% 3P 3PA 3P% 2P 2PA 2P% eFG%
        FT FTA FT% ORB DRB TRB AST STL BLK TOV PF PTS
      ].freeze

      ONE_HOT_POSITION_NAMES = CANONICAL_POSITIONS.map { |pos| "Pos_#{pos}" }.freeze

      FEATURE_NAMES = (NUMERICAL_FEATURE_NAMES + ONE_HOT_POSITION_NAMES).freeze

      ##
      # Codifica o rótulo de classe textual em float binário (1.0 ou 0.0).
      # @param performance_str [String] Rótulo ('Good' ou 'Bad').
      # @return [Float] 1.0 para 'Good', 0.0 para 'Bad'.
      #
      def self.encode_target(performance_str)
        case performance_str.to_s.strip.downcase
        when 'good' then 1.0
        when 'bad'  then 0.0
        else
          raise MLPEngine::DataValidationError.new(
            "Rótulo de desempenho desconhecido: #{performance_str.inspect}. Esperado 'Good' ou 'Bad'.",
            { performance: performance_str }
          )
        end
      end

      ##
      # Converte a posição do jogador em um vetor One-Hot de 5 dimensões binárias.
      # @param pos_str [String] Posição (ex: 'PG', 'SF', 'SF-SG').
      # @return [Array<Float>] Vetor binário correspondente a [Pos_PG, Pos_SG, Pos_SF, Pos_PF, Pos_C].
      #
      def self.encode_position(pos_str)
        primary_pos = pos_str.to_s.split('-').first.to_s.strip.upcase

        unless CANONICAL_POSITIONS.include?(primary_pos)
          raise MLPEngine::DataValidationError.new(
            "Posição primária desconhecida: #{primary_pos.inspect} a partir de #{pos_str.inspect}.",
            { position: pos_str, primary_position: primary_pos }
          )
        end

        CANONICAL_POSITIONS.map { |pos| pos == primary_pos ? 1.0 : 0.0 }
      end

      ##
      # Transforma um conjunto de registros limpos em matriz de features (X), vetor alvo (y) e metadados.
      # @param records [Array<Hash>] Registros sanitizados.
      # @return [Hash] Dicionário com :features (Array<Array<Float>>), :targets (Array<Float>), :metadata (Array<Hash>).
      #
      def self.encode_dataset(records)
        features = []
        targets = []
        metadata = []

        records.each do |row|
          # 1. Metadados descritivos para auditoria e relatórios
          meta = {
            player: row['Player'],
            team: row['Tm'],
            pos: row['Pos'],
            pts: row['PTS'],
            mp: row['MP'],
            original_performance: row['Performance']
          }
          metadata << meta

          # 2. Target binário (se presente)
          targets << (row['Performance'] ? encode_target(row['Performance']) : nil)

          # 3. Features numéricas contínuas
          num_vals = NUMERICAL_FEATURE_NAMES.map { |col| row[col].to_f }

          # 4. Features categóricas de posição One-Hot
          pos_vals = encode_position(row['Pos'])

          # Concatena todas as variáveis de entrada
          features << (num_vals + pos_vals)
        end

        {
          features: features,
          targets: targets,
          metadata: metadata,
          feature_names: FEATURE_NAMES
        }
      end
    end
  end
end
