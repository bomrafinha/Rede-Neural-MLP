# frozen_string_literal: true

Rails.application.routes.draw do
  root 'dashboard#index'

  get '/status', to: 'dashboard#status'
  get '/recalculate_threshold', to: 'dashboard#recalculate_threshold'
end
