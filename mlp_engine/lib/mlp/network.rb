require 'json'
require_relative '../version'
require_relative '../errors'
require_relative '../logger'
require_relative 'math_utils'
require_relative 'activations'
require_relative 'losses'
require_relative 'layer'
require_relative 'optimizers'

module MLPEngine
  module MLP
    ##
    # Rede Neural Perceptron Multicamadas (Multi-Layer Perceptron - MLP) em Ruby Puro.
    #
    # Arquitetura Geral:
    # - Camada de Entrada: n_in dimensões (atributos normalizados do jogador).
    # - Camadas Ocultas: 1 ou mais camadas densas com ativação (ex: ReLU ou Sigmoide).
    # - Camada de Saída: 1 neurônio com ativação Sigmoide para probabilidade \hat{y} \in (0, 1).
    #
    # Algoritmos Integrados:
    # - Propagação Direta (Feedforward Pass)
    # - Retropropagação do Erro (Backpropagation via Regra da Cadeia)
    # - Atualização via Otimizadores (SGD / Mini-Batch com Momentum e Decaimento)
    # - Monitoramento de Épocas com Early Stopping e Embaralhamento de Época
    # - Serialização completa e reconstituição em formato JSON padronizado
    #
    class Network
      attr_reader :layers, :loss_type, :normalizer_params
      attr_accessor :history

      ##
      # Inicializa uma rede neural MLP vazia.
      # @param loss_type [Symbol, String] Tipo de função de perda (:bce ou :mse). Padrão: :bce.
      #
      def initialize(loss_type: :bce)
        @layers = []
        @loss_type = loss_type.to_sym
        @normalizer_params = nil
        @history = {
          epochs: [],
          train_loss: [],
          val_loss: [],
          train_acc: [],
          val_acc: []
        }
      end

      ##
      # Adiciona uma camada densa sequencial à rede neural.
      # @param layer [Layer] Instância da classe Layer a encadear.
      # @return [Network] A própria rede para encadeamento fluente (method chaining).
      #
      def add_layer(layer)
        unless @layers.empty?
          prev_layer = @layers.last
          unless prev_layer.output_size == layer.input_size
            raise MLPEngine::DimensionMismatchError.new(
              "Incompatibilidade de dimensões entre camadas consecutivas: " \
              "camada anterior produz #{prev_layer.output_size} saídas, " \
              "mas nova camada espera #{layer.input_size} entradas.",
              { previous_output: prev_layer.output_size, layer_input: layer.input_size }
            )
          end
        end

        @layers << layer
        self
      end

      ##
      # Executa a Propagação Direta (Feedforward) de um vetor de entrada através de todas as camadas.
      # @param input_vector [Array<Float>] Vetor de entrada com dimensionalidade igual à da primeira camada.
      # @return [Float, Array<Float>] Valor escalar (se 1 saída) ou vetor de predição \hat{y}.
      #
      def forward(input_vector)
        if @layers.empty?
          raise MLPEngine::Error.new("Não é possível executar forward em uma rede sem camadas.")
        end

        # Validação da dimensão da primeira camada
        expected_in = @layers.first.input_size
        unless input_vector.size == expected_in
          raise MLPEngine::DimensionMismatchError.new(
            "Vetor de entrada tem tamanho #{input_vector.size}, esperado #{expected_in}.",
            { expected: expected_in, got: input_vector.size }
          )
        end

        # Propaga a ativação camada por camada
        current_activation = input_vector
        @layers.each do |layer|
          current_activation = layer.forward(current_activation)
        end

        # Retorna o escalar diretamente se a camada de saída possuir 1 único neurônio
        if current_activation.size == 1
          current_activation.first
        else
          current_activation
        end
      end

      ##
      # Realiza a predição da classe binária (0 ou 1) aplicando um limiar (threshold).
      # @param input_vector [Array<Float>] Vetor de atributos do jogador.
      # @param threshold [Float] Ponto de corte para decisão (padrão: 0.5).
      # @return [Integer] 1 se \hat{y} >= threshold, caso contrário 0.
      #
      def predict(input_vector, threshold = 0.5)
        prob = forward(input_vector)
        prob >= threshold ? 1 : 0
      end

      ##
      # Executa a Retropropagação do Erro (Backpropagation) para um único exemplo.
      # Calcula os gradientes analíticos de pesos e biases utilizando a regra da cadeia.
      # @param actual_target [Numeric] Rótulo verdadeiro y (0.0 ou 1.0).
      #
      def backward(actual_target)
        if @layers.empty?
          raise MLPEngine::Error.new("Não é possível executar backward em uma rede sem camadas.")
        end

        last_idx = @layers.size - 1
        output_layer = @layers[last_idx]

        # 1. Delta da Camada de Saída (\delta^{(L)})
        y_hat = output_layer.cached_activations
        z_out = output_layer.cached_z

        y_true_array = actual_target.is_a?(Array) ? actual_target : [actual_target.to_f]
        deltas = y_hat.each_with_index.map do |pred_val, idx|
          Losses.output_delta(@loss_type, y_true_array[idx], pred_val, z_out[idx])
        end

        # Acumula gradientes da camada de saída
        output_layer.accumulate_gradients(deltas)

        # 2. Retropropagação para as camadas ocultas (do penúltimo índice até 0)
        current_deltas = deltas

        (last_idx - 1).downto(0) do |l_idx|
          curr_layer = @layers[l_idx]
          next_layer = @layers[l_idx + 1]

          # \delta_j^{(l)} = (\sum_k W_{kj}^{(l+1)} \delta_k^{(l+1)}) * f'(z_j^{(l)})
          hidden_deltas = Array.new(curr_layer.output_size) do |j|
            error_sum = 0.0
            next_layer.weights.each_with_index do |next_row, k|
              error_sum += next_row[j] * current_deltas[k]
            end

            deriv = Activations.derivative(
              curr_layer.activation_name,
              curr_layer.cached_z[j],
              curr_layer.cached_activations[j]
            )

            error_sum * deriv
          end

          curr_layer.accumulate_gradients(hidden_deltas)
          current_deltas = hidden_deltas
        end
      end

      ##
      # Loop completo de treinamento com suporte a Mini-Batch, Early Stopping e monitoramento.
      # @param train_x [Array<Array<Float>>] Matriz de treino.
      # @param train_y [Array<Float>] Alvos de treino.
      # @param val_x [Array<Array<Float>>, nil] Matriz de validação.
      # @param val_y [Array<Float>, nil] Alvos de validação.
      # @param epochs [Integer] Número máximo de épocas.
      # @param learning_rate [Float] Taxa de aprendizado inicial.
      # @param batch_size [Integer] Tamanho do mini-lote.
      # @param optimizer [Object, nil] Otimizador customizado (padrão: SGD).
      # @param patience [Integer] Épocas de paciência para Early Stopping (nil para desativar).
      # @param verbose [Boolean] Se verdadeiro, imprime o progresso a cada K épocas.
      # @param seed [Integer] Semente para reprodução do embaralhamento de épocas.
      #
      def train(train_x, train_y, val_x: nil, val_y: nil, epochs: 100, learning_rate: 0.1,
                batch_size: 16, optimizer: nil, patience: 30, verbose: true, seed: 42)
        optimizer ||= SGD.new(learning_rate)
        rng = Random.new(seed)
        num_samples = train_x.size

        best_val_loss = Float::INFINITY
        patience_counter = 0

        MLPEngine.logger.info("Iniciando treinamento: #{epochs} épocas, lr=#{learning_rate}, batch_size=#{batch_size}, amostras=#{num_samples}.")

        (1..epochs).each do |epoch|
          # 1. Embaralhamento determinístico das amostras a cada nova época (Epoch Shuffle)
          shuffled_indices = (0...num_samples).to_a.shuffle(random: rng)

          # 2. Processamento em Mini-Batches
          shuffled_indices.each_slice(batch_size) do |batch_idx|
            # Garante que acumuladores de gradiente iniciem limpos para o lote
            @layers.each(&:reset_gradients!)

            batch_idx.each do |idx|
              sample_x = train_x[idx]
              sample_y = train_y[idx]

              forward(sample_x)
              backward(sample_y)
            end

            # Aplica atualização dos parâmetros normalizada pelo tamanho do lote
            optimizer.step(@layers, batch_idx.size)
          end

          # Aplica decaimento da taxa se configurado
          optimizer.update_learning_rate!(epoch)

          # 3. Métricas da Época no Treino
          train_loss, train_acc = evaluate_dataset(train_x, train_y)

          # 4. Métricas da Época na Validação
          val_loss, val_acc = val_x && val_y ? evaluate_dataset(val_x, val_y) : [train_loss, train_acc]

          # Gravação no histórico para relatórios e gráficos
          @history[:epochs] << epoch
          @history[:train_loss] << train_loss
          @history[:val_loss] << val_loss
          @history[:train_acc] << train_acc
          @history[:val_acc] << val_acc

          if verbose && (epoch % [epochs / 10, 1].max == 0 || epoch == 1 || epoch == epochs)
            MLPEngine.logger.info(
              "Época %4d/%d | Train Loss: %.5f | Val Loss: %.5f | Train Acc: %6.2f%% | Val Acc: %6.2f%%" %
              [epoch, epochs, train_loss, val_loss, train_acc * 100.0, val_acc * 100.0]
            )
          end

          # 5. Early Stopping
          if patience && val_x && val_y
            if val_loss < (best_val_loss - 1e-5)
              best_val_loss = val_loss
              patience_counter = 0
            else
              patience_counter += 1
              if patience_counter >= patience
                MLPEngine.logger.info("Early stopping disparado na época #{epoch}. Melhor val_loss: #{best_val_loss.round(5)}")
                break
              end
            end
          end
        end

        MLPEngine.logger.info("Treinamento concluído com sucesso.")
        @history
      end

      ##
      # Avalia perda média e acurácia sobre um dataset completo.
      # @param features [Array<Array<Float>>] Matriz de entrada.
      # @param targets [Array<Float>] Vetor de alvos.
      # @return [Array<Float>] [perda_media, acuracia].
      #
      def evaluate_dataset(features, targets, threshold = 0.5)
        total_loss = 0.0
        correct_count = 0

        features.each_with_index do |x, idx|
          pred_prob = forward(x)
          y_true = targets[idx]

          loss = @loss_type == :bce ? Losses.bce(y_true, pred_prob) : Losses.mse(y_true, pred_prob)
          total_loss += loss

          pred_bin = pred_prob >= threshold ? 1.0 : 0.0
          correct_count += 1 if (pred_bin - y_true).abs < 1e-5
        end

        avg_loss = total_loss / features.size
        accuracy = correct_count.to_f / features.size
        [avg_loss, accuracy]
      end

      ##
      # Registra parâmetros do normalizador para serialização e inferência consistente.
      #
      def set_normalizer_params(params_hash)
        @normalizer_params = params_hash
      end

      ##
      # Salva o modelo completo, topologia, pesos, biases e parâmetros de normalização em arquivo JSON.
      # @param filepath [String] Caminho do arquivo a ser gravado em output/.
      #
      def save_json(filepath)
        FileUtils.mkdir_p(File.dirname(filepath))
        topology = [@layers.first.input_size] + @layers.map(&:output_size)

        payload = {
          metadata: {
            created_at: Time.now.utc.iso8601,
            engine_version: MLPEngine::VERSION,
            loss_type: @loss_type.to_s,
            topology: topology
          },
          normalizer: @normalizer_params,
          layers: @layers.map(&:to_h)
        }

        File.write(filepath, JSON.pretty_generate(payload))
        MLPEngine.logger.info("Modelo neural salvo com sucesso em: #{filepath}")
      end

      ##
      # Carrega e reconstrói uma rede neural treinada a partir de um arquivo JSON.
      # @param filepath [String] Caminho do arquivo JSON a carregar.
      # @return [Network] Instância restaurada da rede neural.
      #
      def self.load_json(filepath)
        unless File.exist?(filepath)
          raise MLPEngine::FileIOError.new("Arquivo de modelo JSON não encontrado: #{filepath}")
        end

        data = JSON.parse(File.read(filepath))
        loss_type = (data.dig('metadata', 'loss_type') || :bce).to_sym
        net = new(loss_type: loss_type)

        if data['normalizer']
          net.set_normalizer_params(data['normalizer'])
        end

        (data['layers'] || []).each do |layer_hash|
          net.add_layer(Layer.from_h(layer_hash))
        end

        MLPEngine.logger.info("Modelo neural carregado com sucesso a partir de: #{filepath}")
        net
      end
    end
  end
end
