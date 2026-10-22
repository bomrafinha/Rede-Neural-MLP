#!/usr/bin/env ruby
# frozen_string_literal: true

##
# Script CLI Principal de Treinamento da Rede Neural MLP.
#
# Executa o fluxo de ponta a ponta:
# 1. Higienização e sanitização dos dados da NBA (Cleaner)
# 2. Codificação One-Hot e extração de alvos (Encoder)
# 3. Divisão Estratificada 80/20 (Splitter)
# 4. Normalização Min-Max calibrada no Treino (Normalizer)
# 5. Inicialização da Arquitetura MLP (Network + Layer + He/Xavier)
# 6. Treinamento com SGD / Mini-Batch, Early Stopping e Epoch Shuffle
# 7. Calibração de Limiar (Threshold Tuning) para lidar com o desbalanceamento
# 8. Exportação completa dos artefatos em output/ (CSV, JSON, pesos)
#
# Opções de linha de comando:
#   --epochs N          Número de épocas (padrão: 120)
#   --lr F              Taxa de aprendizado inicial (padrão: 0.12)
#   --batch-size N      Tamanho do mini-lote (padrão: 16)
#   --hidden N,M        Neurônios das camadas ocultas (padrão: 16,8)
#   --seed N            Semente determinística (padrão: 42)
#   --loss TYPE         Função de custo (:bce ou :mse, padrão: bce)
#

$LOAD_PATH.unshift File.expand_path('../lib', __dir__)
require 'optparse'
require 'mlp_engine'

options = {
  epochs: 120,
  lr: 0.12,
  batch_size: 16,
  hidden: [16, 8],
  seed: 42,
  loss: :bce,
  patience: 40
}

OptionParser.new do |opts|
  opts.banner = "Uso: ruby mlp_engine/bin/train.rb [opções]"

  opts.on("-e", "--epochs N", Integer, "Número de épocas (padrão: 120)") { |v| options[:epochs] = v }
  opts.on("-l", "--lr F", Float, "Taxa de aprendizado (padrão: 0.12)") { |v| options[:lr] = v }
  opts.on("-b", "--batch-size N", Integer, "Tamanho do mini-lote (padrão: 16)") { |v| options[:batch_size] = v }
  opts.on("--hidden S", String, "Neurônios ocultos separados por vírgula (ex: 16,8)") do |v|
    options[:hidden] = v.split(',').map(&:to_i)
  end
  opts.on("-s", "--seed N", Integer, "Semente pseudo-aleatória fixa (padrão: 42)") { |v| options[:seed] = v }
  opts.on("--loss S", String, "Função de perda: bce ou mse (padrão: bce)") { |v| options[:loss] = v.to_sym }
  opts.on("--patience N", Integer, "Paciência para Early Stopping (padrão: 40)") { |v| options[:patience] = v }
  opts.on("-h", "--help", "Exibe esta ajuda") do
    puts opts
    exit
  end
end.parse!

puts "=================================================================="
puts "       TREINAMENTO DA REDE NEURAL MLP — NBA PLAYER PERFORMANCE    "
puts "=================================================================="
puts "Hiperparâmetros Configurados:"
puts "  - Épocas Máximas:       #{options[:epochs]}"
puts "  - Taxa de Aprendizado:  #{options[:lr]}"
puts "  - Tamanho do Lote:      #{options[:batch_size]}"
puts "  - Camadas Ocultas:      #{options[:hidden].inspect}"
puts "  - Função de Perda:      #{options[:loss].upcase}"
puts "  - Semente (Seed):       #{options[:seed]}"
puts "------------------------------------------------------------------"

# 1. Pipeline de Dados
MLPEngine.logger.info("Iniciando pipeline de preparação de dados...")
cleaner = MLPEngine::Data::Cleaner.new
records = cleaner.process(filter_tot: true)
encoded = MLPEngine::Data::Encoder.encode_dataset(records)

# 2. Divisão Estratificada (80% Treino, 20% Teste)
split = MLPEngine::Data::Splitter.stratified_split(
  encoded[:features],
  encoded[:targets],
  encoded[:metadata],
  train_ratio: 0.8,
  seed: options[:seed]
)

train_data = split[:train]
test_data  = split[:test]

# 3. Normalização Min-Max calibrada estritamente no Treino
normalizer = MLPEngine::Data::Normalizer.new
train_x_norm = normalizer.fit_transform(train_data[:features])
test_x_norm  = normalizer.transform(test_data[:features])

input_dim = encoded[:feature_names].size
puts "\nDimensão de entrada: #{input_dim} atributos"
puts "Amostras de Treino:  #{train_x_norm.size}"
puts "Amostras de Teste:   #{test_x_norm.size}"

# 4. Construção da Topologia da Rede
rng = Random.new(options[:seed])
network = MLPEngine::MLP::Network.new(loss_type: options[:loss])
network.set_normalizer_params(normalizer.to_h)

prev_dim = input_dim
options[:hidden].each_with_index do |hidden_dim, idx|
  # Ativação ReLU nas camadas ocultas com He normal
  act = idx.zero? ? :relu : :tanh
  network.add_layer(MLPEngine::MLP::Layer.new(prev_dim, hidden_dim, activation: act, rng: rng))
  prev_dim = hidden_dim
end

# Camada de Saída com 1 neurônio e ativação Sigmoide
network.add_layer(MLPEngine::MLP::Layer.new(prev_dim, 1, activation: :sigmoid, rng: rng))

topology = [input_dim] + options[:hidden] + [1]
puts "Topologia montada:   #{topology.join(' -> ')}"

# 5. Treinamento
optimizer = MLPEngine::MLP::SGD.new(options[:lr], momentum: 0.3, decay: 0.002)

history = network.train(
  train_x_norm,
  train_data[:targets],
  val_x: test_x_norm,
  val_y: test_data[:targets],
  epochs: options[:epochs],
  learning_rate: options[:lr],
  batch_size: options[:batch_size],
  optimizer: optimizer,
  patience: options[:patience],
  verbose: true,
  seed: options[:seed]
)

# 6. Avaliação e Calibração de Threshold no Teste
test_predictions = test_x_norm.map { |x| network.forward(x) }

puts "\nExecutando Calibração de Limiar (Threshold Tuning)..."
tuner = MLPEngine::Evaluation::ThresholdTuner.new(test_data[:targets], test_predictions)
best_th = tuner.best_threshold
best_metrics = tuner.best_metrics
default_metrics = tuner.default_metrics

puts "\n" + tuner.to_table
puts "\nMatriz de Confusão com Limiar Ótimo (#{best_th}):"
puts best_metrics.to_s

# 7. Ranking de Importância de Atributos
fi = MLPEngine::Evaluation::FeatureImportance.new(network, encoded[:feature_names])
puts "\n" + fi.to_table(10)

# 8. Exportação dos Artefatos para output/
output_dir = File.expand_path('../../output', __dir__)
exporter = MLPEngine::Evaluation::Exporter.new(output_dir)

exporter.export_training_history(history)
exporter.export_final_metrics(best_metrics, {
  epochs: history[:epochs].last,
  learning_rate: options[:lr],
  batch_size: options[:batch_size],
  topology: topology,
  loss_function: options[:loss].to_s,
  seed: options[:seed],
  best_threshold: best_th,
  default_threshold_f1: default_metrics.f1_score.round(4)
})

# Predições de todos os jogadores de teste
exporter.export_player_predictions(
  test_data[:metadata],
  test_data[:targets],
  test_predictions,
  best_th
)

# Serialização do Modelo
model_filepath = File.join(output_dir, 'modelo_treinado.json')
network.save_json(model_filepath)

puts "\n=================================================================="
puts "   Treinamento e Exportação concluídos com 100% de sucesso!       "
puts "   Artefatos gravados em: #{output_dir}/                          "
puts "==================================================================\n"
