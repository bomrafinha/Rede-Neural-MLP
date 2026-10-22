# frozen_string_literal: true

class DashboardController < ApplicationController
  def index
    @metrics_data = ResultsLoader.load_metrics
    @history      = ResultsLoader.load_history
    @predictions  = ResultsLoader.load_predictions
    @logs         = ResultsLoader.load_logs(50)
    @signature    = ResultsLoader.signature

    @metrics = @metrics_data['metrics'] || {}
    @confusion_matrix = @metrics_data['confusion_matrix'] || {}
    @hyperparameters  = @metrics_data['hyperparameters'] || {}

    # Lista completa de jogadores ordenada por probabilidade decrescente
    @all_players = @predictions.sort_by { |p| -p[:predicted_prob] }

    # Filtro ativo (suporta query param na carga inicial e interatividade via JS)
    @filter = params[:filter].presence || 'all'
    @players = filter_players(@all_players, @filter)
  end

  ##
  # Endpoint da API para o File Observer verificar alterações em tempo real.
  #
  def status
    current_sig = ResultsLoader.signature
    last_sig = params[:signature]
    changed = last_sig.present? && last_sig != current_sig

    render json: {
      signature: current_sig,
      changed: changed,
      timestamp: Time.current.iso8601
    }
  end

  ##
  # Endpoint da API para recálculo dinâmico de métricas via slider de threshold.
  #
  def recalculate_threshold
    threshold = params[:threshold].to_f
    data = ResultsLoader.recalculate_for_threshold(threshold)
    render json: data
  end

  private

  def filter_players(players, filter)
    case filter
    when 'tp' then players.select { |p| p[:real_performance] == 'Good' && p[:predicted_class] == 'Good' }
    when 'fp' then players.select { |p| p[:real_performance] == 'Bad'  && p[:predicted_class] == 'Good' }
    when 'fn' then players.select { |p| p[:real_performance] == 'Good' && p[:predicted_class] == 'Bad' }
    when 'tn' then players.select { |p| p[:real_performance] == 'Bad'  && p[:predicted_class] == 'Bad' }
    when 'good' then players.select { |p| p[:real_performance] == 'Good' }
    when 'bad'  then players.select { |p| p[:real_performance] == 'Bad' }
    else players
    end
  end
end
