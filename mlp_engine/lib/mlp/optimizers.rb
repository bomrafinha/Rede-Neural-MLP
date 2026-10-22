# frozen_string_literal: true

require_relative '../errors'
require_relative 'math_utils'

module MLPEngine
  module MLP
    ##
    # Otimizadores para atualização dos pesos sinápticos e biases da rede neural.
    #
    # Implementa:
    # 1. Stochastic Gradient Descent (SGD puro com batch_size = 1)
    # 2. Mini-Batch Gradient Descent (atualização pela média dos gradientes do lote)
    # 3. Momentum Polyak (\beta \in [0, 1)): acelera a convergência em platôs e suaviza oscilações
    #    v \leftarrow \beta \cdot v + \frac{\eta}{|B|} \cdot \nabla L
    #    \theta \leftarrow \theta - v
    # 4. Decaimento da Taxa de Aprendizado (Learning Rate Decay):
    #    \eta_t = \frac{\eta_0}{1 + \text{decay} \cdot t}
    #
    class SGD
      attr_reader :initial_learning_rate, :momentum, :decay
      attr_accessor :learning_rate

      ##
      # Inicializa o otimizador SGD.
      # @param learning_rate [Float] Taxa de aprendizado inicial (\eta).
      # @param momentum [Float] Coeficiente de momento (\beta, padrão: 0.0).
      # @param decay [Float] Taxa de decaimento por época (padrão: 0.0).
      #
      def initialize(learning_rate = 0.1, momentum: 0.0, decay: 0.0)
        @initial_learning_rate = learning_rate.to_f
        @learning_rate = @initial_learning_rate
        @momentum = momentum.to_f
        @decay = decay.to_f

        # Buffers de velocidade para momento: velocities_w[layer_idx], velocities_b[layer_idx]
        @velocities_w = []
        @velocities_b = []
      end

      ##
      # Inicializa ou redimensiona os buffers de velocidade se o momentum estiver ativo.
      # @param layers [Array<Layer>] Lista de camadas da rede.
      #
      def init_velocities!(layers)
        @velocities_w = layers.map do |layer|
          Array.new(layer.output_size) { Array.new(layer.input_size, 0.0) }
        end
        @velocities_b = layers.map do |layer|
          Array.new(layer.output_size, 0.0)
        end
      end

      ##
      # Executa um passo de otimização (atualização de pesos e biases) para todas as camadas.
      # @param layers [Array<Layer>] Camadas cujos parâmetros serão atualizados.
      # @param batch_size [Integer] Tamanho do mini-lote para normalização do gradiente.
      #
      def step(layers, batch_size = 1)
        init_velocities!(layers) if @velocities_w.empty? || @velocities_w.size != layers.size

        scale = 1.0 / [batch_size.to_f, 1.0].max

        layers.each_with_index do |layer, l_idx|
          v_w = @velocities_w[l_idx]
          v_b = @velocities_b[l_idx]

          # 1. Atualização dos Biases
          layer.biases.each_with_index do |b_val, j|
            avg_grad_b = layer.d_biases[j] * scale
            v_b[j] = (@momentum * v_b[j]) + (@learning_rate * avg_grad_b)
            layer.biases[j] = b_val - v_b[j]
          end

          # 2. Atualização dos Pesos
          layer.weights.each_with_index do |row, j|
            row.each_with_index do |w_val, i|
              avg_grad_w = layer.d_weights[j][i] * scale
              v_w[j][i] = (@momentum * v_w[j][i]) + (@learning_rate * avg_grad_w)
              layer.weights[j][i] = w_val - v_w[j][i]
            end
          end

          # Reinicializa acumuladores de gradiente da camada
          layer.reset_gradients!
        end
      end

      ##
      # Aplica o decaimento da taxa de aprendizado ao final de cada época.
      # @param epoch [Integer] Número da época atual (1-indexada).
      #
      def update_learning_rate!(epoch)
        return if @decay.zero?

        @learning_rate = @initial_learning_rate / (1.0 + (@decay * epoch.to_f))
      end

      ##
      # Reinicia o estado do otimizador (velocidades e taxa).
      #
      def reset!
        @learning_rate = @initial_learning_rate
        @velocities_w = []
        @velocities_b = []
      end
    end
  end
end
