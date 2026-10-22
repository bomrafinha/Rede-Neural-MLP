# frozen_string_literal: true

##
# Arquivo Central de Carregamento da Biblioteca MLPEngine.
# Gerencia os imports e requires relativos de todos os subsistemas da Rede Neural em Ruby Puro.
#

require_relative 'version'
require_relative 'errors'
require_relative 'logger'

# Módulos de Dados
require_relative 'data/cleaner' if File.exist?(File.expand_path('data/cleaner.rb', __dir__))
require_relative 'data/encoder' if File.exist?(File.expand_path('data/encoder.rb', __dir__))
require_relative 'data/normalizer' if File.exist?(File.expand_path('data/normalizer.rb', __dir__))
require_relative 'data/splitter' if File.exist?(File.expand_path('data/splitter.rb', __dir__))

# Módulos do Modelo Neural MLP
require_relative 'mlp/math_utils' if File.exist?(File.expand_path('mlp/math_utils.rb', __dir__))
require_relative 'mlp/activations' if File.exist?(File.expand_path('mlp/activations.rb', __dir__))
require_relative 'mlp/losses' if File.exist?(File.expand_path('mlp/losses.rb', __dir__))
require_relative 'mlp/layer' if File.exist?(File.expand_path('mlp/layer.rb', __dir__))
require_relative 'mlp/network' if File.exist?(File.expand_path('mlp/network.rb', __dir__))
require_relative 'mlp/optimizers' if File.exist?(File.expand_path('mlp/optimizers.rb', __dir__))

# Módulos de Avaliação e Métricas
require_relative 'evaluation/confusion_matrix' if File.exist?(File.expand_path('evaluation/confusion_matrix.rb', __dir__))
require_relative 'evaluation/metrics' if File.exist?(File.expand_path('evaluation/metrics.rb', __dir__))
require_relative 'evaluation/threshold_tuner' if File.exist?(File.expand_path('evaluation/threshold_tuner.rb', __dir__))
require_relative 'evaluation/feature_importance' if File.exist?(File.expand_path('evaluation/feature_importance.rb', __dir__))
require_relative 'evaluation/exporter' if File.exist?(File.expand_path('evaluation/exporter.rb', __dir__))

module MLPEngine
end
