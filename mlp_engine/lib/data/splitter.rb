# frozen_string_literal: true

require_relative '../errors'
require_relative '../logger'

module MLPEngine
  module Data
    ##
    # Executa a divisão estratificada (Stratified Train/Test Split) do dataset.
    #
    # Por que a divisão estratificada é obrigatória?
    # O dataset da NBA é altamente desbalanceado (~8.3% a 9.6% de jogadores 'Good').
    # Uma divisão aleatória simples corre o risco severo de concentrar jogadores 'Good' em apenas
    # um dos conjuntos, ou deixar o conjunto de teste com pouquíssimas amostras positivas.
    # A amostragem estratificada garante que as proporções entre classes positivas e negativas
    # sejam rigorosamente preservadas tanto no conjunto de treino quanto no de teste.
    #
    class Splitter
      DEFAULT_SEED = 42
      DEFAULT_TRAIN_RATIO = 0.8

      ##
      # Realiza a divisão estratificada dos dados.
      # @param features [Array<Array<Float>>] Matriz de atributos de entrada (X).
      # @param targets [Array<Float>] Vetor de valores alvo binários (y: 1.0 ou 0.0).
      # @param metadata [Array<Hash>] Metadados descritivos associados a cada exemplo.
      # @param train_ratio [Float] Proporção destinada ao treino (ex: 0.8 para 80%).
      # @param seed [Integer] Semente para reprodução determinística do embaralhamento.
      # @return [Hash] Dicionário contendo dados de treino e teste particionados.
      #
      def self.stratified_split(features, targets, metadata = nil, train_ratio: DEFAULT_TRAIN_RATIO, seed: DEFAULT_SEED)
        unless features.size == targets.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanho das features (#{features.size}) difere do tamanho dos targets (#{targets.size}).",
            { features_count: features.size, targets_count: targets.size }
          )
        end

        metadata ||= Array.new(features.size) { {} }
        rng = Random.new(seed)

        # 1. Agrupar os índices das amostras por classe
        positive_indices = []
        negative_indices = []

        targets.each_with_index do |target, idx|
          if target == 1.0
            positive_indices << idx
          elsif target == 0.0
            negative_indices << idx
          else
            raise MLPEngine::DataValidationError.new(
              "Alvo não binário encontrado no índice #{idx}: #{target.inspect}. Esperado 1.0 ou 0.0.",
              { index: idx, target: target }
            )
          end
        end

        # 2. Embaralhamento pseudo-aleatório controlado por semente fixa
        shuffled_positives = positive_indices.shuffle(random: rng)
        shuffled_negatives = negative_indices.shuffle(random: rng)

        # 3. Cálculo dos pontos de corte para 80% treino e 20% teste
        pos_train_count = (shuffled_positives.size * train_ratio).round
        neg_train_count = (shuffled_negatives.size * train_ratio).round

        train_indices = shuffled_positives[0...pos_train_count] + shuffled_negatives[0...neg_train_count]
        test_indices  = shuffled_positives[pos_train_count..] + shuffled_negatives[neg_train_count..]

        # 4. Embaralhar individualmente cada conjunto para misturar as classes
        train_indices.shuffle!(random: rng)
        test_indices.shuffle!(random: rng)

        # 5. Validação rigorosa de ausência de vazamento de dados (Zero Leakage)
        intersection = train_indices & test_indices
        unless intersection.empty?
          raise MLPEngine::DataValidationError.new(
            "Vazamento de dados crítico detectado! Há #{intersection.size} índices sobrepostos entre treino e teste.",
            { overlapping_indices: intersection }
          )
        end

        # 6. Validação estatística de proporções de classe
        train_pos_prop = train_indices.count { |i| targets[i] == 1.0 }.to_f / train_indices.size
        test_pos_prop  = test_indices.count { |i| targets[i] == 1.0 }.to_f / test_indices.size

        MLPEngine.logger.info(
          "Divisão estratificada concluída com sucesso: " \
          "Treino = #{train_indices.size} amostras (#{(train_pos_prop * 100).round(2)}% Good), " \
          "Teste = #{test_indices.size} amostras (#{(test_pos_prop * 100).round(2)}% Good)."
        )

        {
          train: {
            features: train_indices.map { |i| features[i] },
            targets:  train_indices.map { |i| targets[i] },
            metadata: train_indices.map { |i| metadata[i] },
            indices:  train_indices
          },
          test: {
            features: test_indices.map { |i| features[i] },
            targets:  test_indices.map { |i| targets[i] },
            metadata: test_indices.map { |i| metadata[i] },
            indices:  test_indices
          },
          positive_proportions: {
            train: train_pos_prop,
            test:  test_pos_prop
          }
        }
      end
    end
  end
end
