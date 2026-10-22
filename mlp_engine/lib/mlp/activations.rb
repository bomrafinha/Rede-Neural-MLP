# frozen_string_literal: true

require_relative 'math_utils'

module MLPEngine
  module MLP
    ##
    # Funções de ativação não-lineares e suas respectivas derivadas para o cálculo
    # da propagação direta (Feedforward) e da retropropagação do gradiente (Backpropagation).
    #
    # Funções implementadas:
    # 1. Sigmoide (\sigma): Mapeia \mathbb{R} \to (0, 1). Ideal para probabilidades na saída.
    # 2. ReLU (Rectified Linear Unit): Mapeia z \to \max(0, z). Ideal para camadas ocultas rápidas.
    # 3. Tanh (Tangente Hiperbólica): Mapeia \mathbb{R} \to (-1, 1). Zero-centrada.
    #
    module Activations
      module_function

      # =========================================================================
      # 1. SIGMOIDE
      # =========================================================================

      ##
      # Função Sigmoide: \sigma(z) = \frac{1}{1 + e^{-z}}
      # Protegida contra estouro por MathUtils.safe_exp.
      # @param z [Numeric] Soma ponderada linear do neurônio.
      # @return [Float] Valor de ativação no intervalo (0.0, 1.0).
      #
      def sigmoid(z)
        1.0 / (1.0 + MathUtils.safe_exp(-z))
      end

      ##
      # Derivada analítica da função Sigmoide:
      # \sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))
      # Pode receber z ou a própria ativação já calculada 'a'.
      # @param z [Numeric] Entrada linear original.
      # @param cached_a [Numeric, nil] Ativação pré-calculada para otimização computacional.
      # @return [Float] Gradiente local da ativação.
      #
      def sigmoid_prime(z, cached_a = nil)
        a = cached_a || sigmoid(z)
        a * (1.0 - a)
      end

      # =========================================================================
      # 2. RELU (Rectified Linear Unit)
      # =========================================================================

      ##
      # Função ReLU: f(z) = \max(0.0, z)
      # @param z [Numeric] Entrada linear.
      # @return [Float] 0.0 se z <= 0, caso contrário z.
      #
      def relu(z)
        [0.0, z.to_f].max
      end

      ##
      # Derivada da ReLU:
      # f'(z) = 1.0 se z > 0, caso contrário 0.0
      # @param z [Numeric] Entrada linear.
      # @return [Float] 1.0 ou 0.0.
      #
      def relu_prime(z, _cached_a = nil)
        z.to_f > 0.0 ? 1.0 : 0.0
      end

      # =========================================================================
      # 3. TANH (Tangente Hiperbólica)
      # =========================================================================

      ##
      # Função Tangente Hiperbólica:
      # \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}
      # @param z [Numeric] Entrada linear.
      # @return [Float] Ativação no intervalo (-1.0, 1.0).
      #
      def tanh(z)
        Math.tanh(MathUtils.clamp(z, -300.0, 300.0))
      end

      ##
      # Derivada analítica da Tangente Hiperbólica:
      # \tanh'(z) = 1.0 - \tanh^2(z)
      # @param z [Numeric] Entrada linear.
      # @param cached_a [Numeric, nil] Ativação prévia.
      # @return [Float] Gradiente local.
      #
      def tanh_prime(z, cached_a = nil)
        a = cached_a || tanh(z)
        1.0 - (a**2)
      end

      # =========================================================================
      # ROTEADOR DE ATIVAÇÕES
      # =========================================================================

      ##
      # Aplica a função de ativação correspondente pelo nome simbólico.
      # @param name [Symbol, String] :sigmoid, :relu, ou :tanh.
      # @param z [Numeric] Entrada linear.
      # @return [Float] Ativação resultante.
      #
      def activate(name, z)
        case name.to_sym
        when :sigmoid then sigmoid(z)
        when :relu    then relu(z)
        when :tanh    then tanh(z)
        else
          raise MLPEngine::Error.new("Função de ativação desconhecida: #{name.inspect}")
        end
      end

      ##
      # Aplica a derivada da função de ativação pelo nome simbólico.
      # @param name [Symbol, String] :sigmoid, :relu, ou :tanh.
      # @param z [Numeric] Entrada linear.
      # @param cached_a [Numeric, nil] Ativação em cache.
      # @return [Float] Derivada calculada.
      #
      def derivative(name, z, cached_a = nil)
        case name.to_sym
        when :sigmoid then sigmoid_prime(z, cached_a)
        when :relu    then relu_prime(z, cached_a)
        when :tanh    then tanh_prime(z, cached_a)
        else
          raise MLPEngine::Error.new("Derivada desconhecida para função de ativação: #{name.inspect}")
        end
      end
    end
  end
end
