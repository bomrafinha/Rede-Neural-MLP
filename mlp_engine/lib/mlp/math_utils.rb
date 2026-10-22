# frozen_string_literal: true

require_relative '../errors'

module MLPEngine
  module MLP
    ##
    # Módulo de utilitários matemáticos e de álgebra linear primitiva em Ruby puro.
    #
    # Todos os cálculos são desenvolvidos artesanalmente sem dependências externas,
    # utilizando Arrays nativos do Ruby e protegidos por funções de estabilidade numérica
    # (safe_exp, safe_log, clamp, assert_finite!).
    #
    module MathUtils
      EPSILON = 1e-15
      EXP_LOWER_BOUND = -500.0
      EXP_UPPER_BOUND = 500.0

      module_function

      ##
      # Limita um valor escalar entre um mínimo e um máximo especificados.
      # @param val [Numeric] Valor de entrada.
      # @param min_val [Numeric] Limite inferior.
      # @param max_val [Numeric] Limite superior.
      # @return [Float] Valor limitado.
      #
      def clamp(val, min_val, max_val)
        [[val.to_f, min_val.to_f].max, max_val.to_f].min
      end

      ##
      # Exponenciação segura com proteção contra estouro de ponto flutuante (Overflow / Underflow).
      # Valores além de [-500.0, 500.0] são contidos (clamped) antes de calcular Math.exp(z).
      # @param z [Numeric] Expoente.
      # @return [Float] e^z com segurança numérica.
      #
      def safe_exp(z)
        clamped_z = clamp(z, EXP_LOWER_BOUND, EXP_UPPER_BOUND)
        Math.exp(clamped_z)
      end

      ##
      # Logaritmo natural seguro com proteção contra ln(0) e valores negativos.
      # Aplica a soma de um infinitesimal epsilon para garantir x > 0.
      # @param x [Numeric] Valor de entrada.
      # @param epsilon [Float] Constante infinitesimal de suavização (padrão: 1e-15).
      # @return [Float] ln(max(x, epsilon)).
      #
      def safe_log(x, epsilon = EPSILON)
        safe_x = [x.to_f, epsilon].max
        Math.log(safe_x)
      end

      ##
      # Asserção defensiva "Nível NASA": verifica se um escalar, vetor ou matriz
      # contém apenas números finitos (sem NaN e sem Infinity).
      # Lança NumericalInstabilityError caso qualquer anomalia seja detectada.
      # @param numbers [Numeric, Array] Valor ou coleção de valores a verificar.
      # @param label [String] Rótulo contextual para facilitar o diagnóstico do erro.
      #
      def assert_finite!(numbers, label = 'Variável')
        elements = numbers.is_a?(Array) ? numbers.flatten : [numbers]
        elements.each_with_index do |num, idx|
          float_num = num.to_f
          if float_num.nan?
            raise MLPEngine::NumericalInstabilityError.new(
              "Instabilidade numérica: valor NaN (Not a Number) detectado em #{label} no índice #{idx}.",
              { label: label, index: idx, value: num }
            )
          elsif float_num.infinite?
            raise MLPEngine::NumericalInstabilityError.new(
              "Instabilidade numérica: valor Infinito (#{num}) detectado em #{label} no índice #{idx}.",
              { label: label, index: idx, value: num }
            )
          end
        end
        true
      end

      ##
      # Calcula o produto escalar (dot product) entre dois vetores 1D de mesmo tamanho.
      # Fórmula: \sum_{i=1}^{n} a_i \cdot b_i
      # @param vec_a [Array<Numeric>] Primeiro vetor.
      # @param vec_b [Array<Numeric>] Segundo vetor.
      # @return [Float] Escalar resultante da soma dos produtos.
      #
      def dot_product(vec_a, vec_b)
        unless vec_a.size == vec_b.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos incompatíveis para produto escalar: vec_a (#{vec_a.size}) vs vec_b (#{vec_b.size}).",
            { size_a: vec_a.size, size_b: vec_b.size }
          )
        end

        sum = 0.0
        vec_a.each_with_index do |val, idx|
          sum += val.to_f * vec_b[idx].to_f
        end
        sum
      end

      ##
      # Multiplica uma matriz W (tamanho n_out x n_in) por um vetor x (tamanho n_in).
      # Resulta em um vetor de tamanho n_out, onde cada elemento j é o produto escalar da linha j de W por x.
      # Fórmula: y_j = \sum_{i=1}^{n_{in}} W_{ji} \cdot x_i
      # @param matrix [Array<Array<Numeric>>] Matriz de pesos (n_out linhas x n_in colunas).
      # @param vector [Array<Numeric>] Vetor de entrada (tamanho n_in).
      # @return [Array<Float>] Vetor resultante (tamanho n_out).
      #
      def matrix_vector_mult(matrix, vector)
        n_in = vector.size
        matrix.map.with_index do |row, row_idx|
          unless row.size == n_in
            raise MLPEngine::DimensionMismatchError.new(
              "Incompatibilidade na multiplicação matriz-vetor: linha #{row_idx} tem tamanho #{row.size}, mas o vetor tem tamanho #{n_in}.",
              { row_index: row_idx, row_size: row.size, vector_size: n_in }
            )
          end
          dot_product(row, vector)
        end
      end

      ##
      # Realiza a soma elemento-a-elemento de dois vetores: (a + b).
      # @param vec_a [Array<Numeric>] Primeiro vetor.
      # @param vec_b [Array<Numeric>] Segundo vetor.
      # @return [Array<Float>] Vetor com as somas.
      #
      def vector_add(vec_a, vec_b)
        unless vec_a.size == vec_b.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos incompatíveis para soma de vetores: #{vec_a.size} vs #{vec_b.size}.",
            { size_a: vec_a.size, size_b: vec_b.size }
          )
        end

        vec_a.map.with_index { |val, idx| val.to_f + vec_b[idx].to_f }
      end

      ##
      # Realiza a subtração elemento-a-elemento de dois vetores: (a - b).
      # @param vec_a [Array<Numeric>] Primeiro vetor (minuendo).
      # @param vec_b [Array<Numeric>] Segundo vetor (subtraendo).
      # @return [Array<Float>] Vetor com as diferenças.
      #
      def vector_sub(vec_a, vec_b)
        unless vec_a.size == vec_b.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos incompatíveis para subtração de vetores: #{vec_a.size} vs #{vec_b.size}.",
            { size_a: vec_a.size, size_b: vec_b.size }
          )
        end

        vec_a.map.with_index { |val, idx| val.to_f - vec_b[idx].to_f }
      end

      ##
      # Realiza a multiplicação elemento-a-elemento (Produto de Hadamard): a \odot b.
      # Utilizado no cálculo dos deltas do backpropagation com a derivada da função de ativação.
      # @param vec_a [Array<Numeric>] Primeiro vetor.
      # @param vec_b [Array<Numeric>] Segundo vetor.
      # @return [Array<Float>] Vetor resultante.
      #
      def hadamard_product(vec_a, vec_b)
        unless vec_a.size == vec_b.size
          raise MLPEngine::DimensionMismatchError.new(
            "Tamanhos incompatíveis para produto de Hadamard: #{vec_a.size} vs #{vec_b.size}.",
            { size_a: vec_a.size, size_b: vec_b.size }
          )
        end

        vec_a.map.with_index { |val, idx| val.to_f * vec_b[idx].to_f }
      end

      ##
      # Multiplica todos os elementos de um vetor por um valor escalar c: c \cdot v.
      # @param scalar [Numeric] Fator de escala.
      # @param vector [Array<Numeric>] Vetor a ser multiplicado.
      # @return [Array<Float>] Novo vetor escalado.
      #
      def scalar_mult(scalar, vector)
        s = scalar.to_f
        vector.map { |val| val.to_f * s }
      end

      ##
      # Calcula a norma euclidiana (L2) de um vetor: \sqrt{\sum v_i^2}.
      # @param vector [Array<Numeric>] Vetor de entrada.
      # @return [Float] Norma L2.
      #
      def vector_norm(vector)
        Math.sqrt(vector.sum { |v| v.to_f**2 })
      end
    end
  end
end
