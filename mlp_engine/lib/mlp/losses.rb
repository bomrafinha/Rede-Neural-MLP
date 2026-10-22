# frozen_string_literal: true

require_relative 'math_utils'

module MLPEngine
  module MLP
    ##
    # Funções de Perda (Loss / Cost Functions) e seus respectivos gradientes em relação à saída.
    #
    # 1. Erro Quadrático Médio (MSE - Mean Squared Error):
    #    - Fórmula: L = 0.5 * (y - \hat{y})^2
    #    - Derivada: \frac{\partial L}{\partial \hat{y}} = \hat{y} - y
    # 2. Entropia Cruzada Binária (BCE - Binary Cross-Entropy):
    #    - Fórmula: L = - [ y \ln(\hat{y} + \epsilon) + (1 - y) \ln(1 - \hat{y} + \epsilon) ]
    #    - Derivada: \frac{\partial L}{\partial \hat{y}} = \frac{\hat{y} - y}{(\hat{y} + \epsilon)(1 - \hat{y} + \epsilon)}
    #    - Propriedade Fundamental: Quando combinada com a ativação Sigmoide na camada de saída,
    #      a regra da cadeia cancela o denominador e simplifica perfeitamente para:
    #      \delta_{out} = \frac{\partial L}{\partial \hat{y}} \cdot \sigma'(z_{out}) = \hat{y} - y
    #
    module Losses
      EPSILON = 1e-15

      module_function

      # =========================================================================
      # 1. ERRO QUADRÁTICO MÉDIO (MSE)
      # =========================================================================

      ##
      # Calcula a perda do Erro Quadrático Médio para um exemplo individual ou batch.
      # @param y_true [Numeric, Array<Numeric>] Valor real (0.0 ou 1.0).
      # @param y_pred [Numeric, Array<Numeric>] Valor previsto pelo modelo (\hat{y}).
      # @return [Float] Valor da perda MSE.
      #
      def mse(y_true, y_pred)
        if y_true.is_a?(Array)
          sum_err = y_true.each_with_index.sum do |target, idx|
            diff = y_pred[idx].to_f - target.to_f
            0.5 * (diff**2)
          end
          sum_err / y_true.size
        else
          diff = y_pred.to_f - y_true.to_f
          0.5 * (diff**2)
        end
      end

      ##
      # Gradiente analítico da perda MSE em relação a \hat{y}:
      # \frac{\partial L}{\partial \hat{y}} = \hat{y} - y
      # @param y_true [Numeric] Valor real.
      # @param y_pred [Numeric] Valor previsto.
      # @return [Float] Gradiente.
      #
      def mse_prime(y_true, y_pred)
        y_pred.to_f - y_true.to_f
      end

      # =========================================================================
      # 2. BINARY CROSS-ENTROPY (BCE)
      # =========================================================================

      ##
      # Calcula a perda Binary Cross-Entropy protegida com epsilon.
      # L = - [ y \ln(\hat{y} + \epsilon) + (1 - y) \ln(1 - \hat{y} + \epsilon) ]
      # @param y_true [Numeric, Array<Numeric>] Rótulo real.
      # @param y_pred [Numeric, Array<Numeric>] Probabilidade prevista no intervalo (0, 1).
      # @param epsilon [Float] Constante infinitesimal de estabilidade numérica.
      # @return [Float] Valor da perda BCE (sempre >= 0).
      #
      def bce(y_true, y_pred, epsilon = EPSILON)
        if y_true.is_a?(Array)
          sum_loss = y_true.each_with_index.sum do |yt, idx|
            yp = y_pred[idx]
            single_bce(yt, yp, epsilon)
          end
          sum_loss / y_true.size
        else
          single_bce(y_true, y_pred, epsilon)
        end
      end

      def single_bce(yt, yp, epsilon)
        y = yt.to_f
        p = yp.to_f
        # Clamping de probabilidade para evitar log(0)
        p = MathUtils.clamp(p, epsilon, 1.0 - epsilon)
        loss = -(y * Math.log(p) + (1.0 - y) * Math.log(1.0 - p))
        [loss, 0.0].max
      end

      ##
      # Gradiente do BCE em relação a \hat{y}:
      # \frac{\partial L}{\partial \hat{y}} = \frac{\hat{y} - y}{(\hat{y} + \epsilon)(1 - \hat{y} + \epsilon)}
      #
      def bce_prime(y_true, y_pred, epsilon = EPSILON)
        y = y_true.to_f
        p = MathUtils.clamp(y_pred.to_f, epsilon, 1.0 - epsilon)
        (p - y) / (p * (1.0 - p))
      end

      ##
      # Cálculo do Delta de Saída (\delta^{(L)}) com simplificação matemática direta:
      # - Para Sigmoide + BCE: \delta = \hat{y} - y
      # - Para Sigmoide + MSE: \delta = (\hat{y} - y) * \sigma'(z) = (\hat{y} - y) * \hat{y}(1 - \hat{y})
      # @param loss_type [Symbol, String] :bce ou :mse.
      # @param y_true [Numeric] Rótulo real.
      # @param y_pred [Numeric] Predição (\hat{y}).
      # @param z_out [Numeric, nil] Soma linear pré-ativação da camada de saída.
      # @return [Float] Erro delta propagado para trás.
      #
      def output_delta(loss_type, y_true, y_pred, z_out = nil)
        yt = y_true.to_f
        yp = y_pred.to_f

        case loss_type.to_sym
        when :bce
          # Simplificação exata de Sigmoide com Cross-Entropy
          yp - yt
        when :mse
          # Regra da cadeia: dL/dy_pred * dy_pred/dz
          sig_prime = yp * (1.0 - yp)
          (yp - yt) * sig_prime
        else
          raise MLPEngine::Error.new("Tipo de perda não suportado para cálculo de delta: #{loss_type.inspect}")
        end
      end
    end
  end
end
