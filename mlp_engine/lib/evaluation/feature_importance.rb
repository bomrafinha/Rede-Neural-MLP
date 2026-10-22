# frozen_string_literal: true

require_relative '../errors'

module MLPEngine
  module Evaluation
    ##
    # Interpretabilidade e Importância de Atributos para o Modelo MLP.
    #
    # Métodos implementados:
    # 1. Magnitude Absoluta dos Pesos Sinápticos da Primeira Camada (Garson / Weight-Magnitude):
    #    I_i = \sum_{j} |W_{ji}^{(1)}|
    #    Quantifica a sensibilidade direta da primeira representação latente em relação à feature i.
    # 2. Análise de Sensibilidade por Perturbação Local (\pm 10%):
    #    Mede a variação média da probabilidade prevista (\Delta \hat{y}) quando um atributo
    #    é perturbado em 10%, mantendo todos os demais fixos (ceteris paribus).
    #
    class FeatureImportance
      attr_reader :feature_names, :network

      ##
      # Inicializa a análise com a rede treinada e a lista de nomes das features.
      # @param network [Network] Rede neural treinada.
      # @param feature_names [Array<String>] Nomes ordenados dos atributos.
      #
      def initialize(network, feature_names)
        @network = network
        @feature_names = feature_names
      end

      ##
      # Calcula a importância de cada atributo pela soma dos módulos dos pesos na camada 1.
      # @return [Array<Hash>] Ranking ordenado descendentemente [:name, :score, :normalized_score].
      #
      def compute_by_weights
        first_layer = @network.layers.first
        weights = first_layer.weights # n_out x n_in

        raw_scores = Array.new(@feature_names.size, 0.0)

        # Para cada feature de entrada i, soma o peso absoluto de conexão para todos os neurônios j
        weights.each do |row|
          row.each_with_index do |w_ji, i|
            raw_scores[i] += w_ji.abs
          end
        end

        total_sum = raw_scores.sum
        total_sum = 1.0 if total_sum.zero?

        ranking = @feature_names.map.with_index do |name, i|
          score = raw_scores[i]
          {
            name: name,
            score: score,
            normalized_score: (score / total_sum) * 100.0
          }
        end

        ranking.sort_by { |item| -item[:score] }
      end

      ##
      # Calcula a importância por Sensibilidade / Perturbação (\pm 10%) sobre um dataset de teste.
      # @param test_features [Array<Array<Float>>] Amostras de teste.
      # @param perturbation_ratio [Float] Razão de perturbação (padrão: 0.10 para 10%).
      # @return [Array<Hash>] Ranking ordenado por impacto na predição média.
      #
      def compute_by_perturbation(test_features, perturbation_ratio = 0.10)
        num_features = @feature_names.size
        impacts = Array.new(num_features, 0.0)

        # Probabilidades base originais
        base_probs = test_features.map { |x| @network.forward(x) }

        num_features.times do |col_idx|
          total_diff = 0.0

          test_features.each_with_index do |x, row_idx|
            perturbed_x = x.dup
            # Perturba positivamente e negativamente
            original_val = perturbed_x[col_idx]
            delta = original_val.abs.positive? ? (original_val * perturbation_ratio) : perturbation_ratio

            perturbed_x[col_idx] = original_val + delta
            prob_plus = @network.forward(perturbed_x)

            perturbed_x[col_idx] = original_val - delta
            prob_minus = @network.forward(perturbed_x)

            diff = ((prob_plus - base_probs[row_idx]).abs + (prob_minus - base_probs[row_idx]).abs) / 2.0
            total_diff += diff
          end

          impacts[col_idx] = total_diff / test_features.size
        end

        total_impact = impacts.sum
        total_impact = 1.0 if total_impact.zero?

        ranking = @feature_names.map.with_index do |name, i|
          score = impacts[i]
          {
            name: name,
            impact: score,
            normalized_impact: (score / total_impact) * 100.0
          }
        end

        ranking.sort_by { |item| -item[:impact] }
      end

      ##
      # Formata o ranking de atributos em tabela ASCII para o terminal e relatórios.
      #
      def to_table(top_n = 15)
        ranking = compute_by_weights.first(top_n)

        lines = []
        lines << "==========================================================="
        lines << "     RANKING DE IMPORTÂNCIA DE ATRIBUTOS (TOP #{top_n})"
        lines << "==========================================================="
        lines << " Pos | Atributo             | Peso Absoluto | Relevância % "
        lines << "-----------------------------------------------------------"

        ranking.each_with_index do |item, idx|
          lines << sprintf(
            " %2d. | %-20s |   %9.4f   |    %6.2f%%   ",
            idx + 1,
            item[:name],
            item[:score],
            item[:normalized_score]
          )
        end

        lines << "==========================================================="
        lines.join("\n")
      end
    end
  end
end
