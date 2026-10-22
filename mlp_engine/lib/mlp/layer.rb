# frozen_string_literal: true

require_relative '../errors'
require_relative 'math_utils'
require_relative 'activations'

module MLPEngine
  module MLP
    ##
    # Representa uma Camada Densa (Dense Fully-Connected Layer) da Rede Neural MLP.
    #
    # Responsabilidades:
    # 1. Armazenar matriz de pesos sinápticos W (tamanho n_out x n_in) e biases b (tamanho n_out).
    # 2. Inicializar pesos deterministicamente conforme a função de ativação:
    #    - Xavier/Glorot Uniforme para Sigmoide e Tanh:
    #      w ~ U(-limit, limit), onde limit = \sqrt{6 / (n_in + n_out)}
    #    - He Normal para ReLU:
    #      w ~ N(0, \sqrt{2 / n_in}), utilizando a transformada de Box-Muller.
    # 3. Propagação Direta (Forward Pass):
    #    z = W * a_in + b, a = f(z).
    # 4. Cachear tensores intermediários para a regra da cadeia no Backpropagation.
    # 5. Acumular gradientes de pesos (d_weights) e biases (d_biases).
    #
    class Layer
      attr_reader :input_size, :output_size, :activation_name
      attr_accessor :weights, :biases, :d_weights, :d_biases
      attr_accessor :cached_inputs, :cached_z, :cached_activations

      ##
      # Inicializa a camada densa.
      # @param input_size [Integer] Dimensão da entrada (n_in).
      # @param output_size [Integer] Número de neurônios da camada (n_out).
      # @param activation [Symbol, String] :sigmoid, :relu ou :tanh.
      # @param rng [Random, nil] Gerador pseudo-aleatório com semente para reprodutibilidade.
      # @param initial_bias [Float] Valor inicial dos biases (padrão: 0.01 ou 0.0).
      #
      def initialize(input_size, output_size, activation: :sigmoid, rng: nil, initial_bias: 0.0)
        @input_size = input_size.to_i
        @output_size = output_size.to_i
        @activation_name = activation.to_sym
        @rng = rng || Random.new(42)

        validate_topology!

        init_weights_and_biases(initial_bias)
        reset_gradients!
      end

      ##
      # Valida as dimensões fornecidas para prevenir anomalias de topologia.
      #
      def validate_topology!
        if @input_size <= 0 || @output_size <= 0
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos de entrada (#{@input_size}) e saída (#{@output_size}) da camada devem ser estritamente positivos.",
            { input_size: @input_size, output_size: @output_size }
          )
        end
      end

      ##
      # Inicializa os pesos e biases utilizando a estratégia ótima para a ativação configurada.
      # @param initial_bias [Float] Valor escalar dos biases iniciais.
      #
      def init_weights_and_biases(initial_bias)
        @weights = Array.new(@output_size) do
          Array.new(@input_size) do
            sample_weight_init
          end
        end

        @biases = Array.new(@output_size, initial_bias.to_f)
      end

      ##
      # Amostra um peso sináptico inicial baseado na ativação configurada.
      #
      def sample_weight_init
        case @activation_name
        when :relu
          # Inicialização He Normal: w ~ N(0, \sqrt{2 / n_in})
          std_dev = Math.sqrt(2.0 / @input_size)
          sample_box_muller(0.0, std_dev)
        when :sigmoid, :tanh
          # Inicialização Xavier / Glorot Uniforme: w ~ U(-limit, limit)
          limit = Math.sqrt(6.0 / (@input_size + @output_size))
          # rand produz valor em [0, 1) -> mapeia para [-limit, limit]
          (@rng.rand * 2.0 * limit) - limit
        else
          # Fallback uniforme padrão
          limit = 1.0 / Math.sqrt(@input_size)
          (@rng.rand * 2.0 * limit) - limit
        end
      end

      ##
      # Gera uma variável aleatória com distribuição Normal N(mean, std_dev)
      # utilizando a transformada exata de Box-Muller em Ruby puro.
      # @param mean [Float] Média.
      # @param std_dev [Float] Desvio-padrão.
      # @return [Float] Valor amostrado.
      #
      def sample_box_muller(mean, std_dev)
        # Evita log(0) garantindo que u1 > 0
        u1 = [@rng.rand, 1e-12].max
        u2 = @rng.rand
        r = Math.sqrt(-2.0 * Math.log(u1))
        theta = 2.0 * Math::PI * u2
        z0 = r * Math.cos(theta)
        mean + (std_dev * z0)
      end

      ##
      # Reinicializa os acumuladores de gradientes para zero (usado a cada batch ou amostra).
      #
      def reset_gradients!
        @d_weights = Array.new(@output_size) { Array.new(@input_size, 0.0) }
        @d_biases  = Array.new(@output_size, 0.0)
      end

      ##
      # Executa a propagação direta (Feedforward) através da camada.
      # z_j = \sum_{i} W_{ji} a_i + b_j
      # a_j = f(z_j)
      # @param input_vector [Array<Float>] Vetor de ativações da camada anterior (tamanho input_size).
      # @return [Array<Float>] Vetor de ativações desta camada (tamanho output_size).
      #
      def forward(input_vector)
        unless input_vector.size == @input_size
          raise MLPEngine::DimensionMismatchError.new(
            "Vetor de entrada tem dimensão #{input_vector.size}, mas a camada espera #{@input_size}.",
            { expected: @input_size, got: input_vector.size }
          )
        end

        # Cacheia as entradas para uso posterior no backpropagation
        @cached_inputs = input_vector.map(&:to_f)

        # z = W * input + b
        linear_combo = MathUtils.matrix_vector_mult(@weights, @cached_inputs)
        @cached_z = MathUtils.vector_add(linear_combo, @biases)

        # a = f(z)
        @cached_activations = @cached_z.map do |z_val|
          Activations.activate(@activation_name, z_val)
        end

        @cached_activations
      end

      ##
      # Acumula os gradientes calculados para pesos e biases a partir do delta da camada (\delta).
      # Fórmula:
      #   \frac{\partial L}{\partial W_{ji}} = \delta_j \cdot a_{in, i}
      #   \frac{\partial L}{\partial b_j} = \delta_j
      # @param deltas [Array<Float>] Vetor de deltas da camada (tamanho output_size).
      #
      def accumulate_gradients(deltas)
        unless deltas.size == @output_size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanho do vetor delta (#{deltas.size}) incompatível com a saída da camada (#{@output_size}).",
            { expected: @output_size, got: deltas.size }
          )
        end

        deltas.each_with_index do |delta_j, j|
          # Gradiente de bias
          @d_biases[j] += delta_j

          # Gradientes de pesos
          @cached_inputs.each_with_index do |a_i, i|
            @d_weights[j][i] += delta_j * a_i
          end
        end
      end

      ##
      # Serializa os parâmetros da camada em um Hash para exportação JSON.
      #
      def to_h
        {
          input_size: @input_size,
          output_size: @output_size,
          activation: @activation_name.to_s,
          weights: @weights,
          biases: @biases
        }
      end

      ##
      # Reconstrói uma camada a partir de um Hash serializado.
      #
      def self.from_h(hash)
        input_sz  = hash[:input_size] || hash['input_size']
        output_sz = hash[:output_size] || hash['output_size']
        act_name  = (hash[:activation] || hash['activation']).to_sym
        layer = new(input_sz, output_sz, activation: act_name)
        layer.weights = (hash[:weights] || hash['weights']).map { |row| row.map(&:to_f) }
        layer.biases  = (hash[:biases] || hash['biases']).map(&:to_f)
        layer
      end
    end
  end
end
