# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../../lib/evaluation/confusion_matrix'
require_relative '../../lib/evaluation/metrics'
require_relative '../../lib/evaluation/threshold_tuner'

puts "\n[Iniciando Testes: Metrics, ConfusionMatrix e ThresholdTuner]"

# 1. Caso sintético conhecido
# actuals:     [1,   1,   0,   0,   0]
# predictions: [0.9, 0.4, 0.2, 0.8, 0.1]
# com threshold = 0.5:
# pred_bin:    [1,   0,   0,   1,   0]
# TP: 1 (idx 0)
# FN: 1 (idx 1)
# FP: 1 (idx 3)
# TN: 2 (idx 2, 4)
actuals = [1.0, 1.0, 0.0, 0.0, 0.0]
predictions = [0.9, 0.4, 0.2, 0.8, 0.1]

mat = MLPEngine::Evaluation::ConfusionMatrix.new(actuals, predictions, 0.5)
TestHelper.assert_equal(1, mat.tp)
TestHelper.assert_equal(1, mat.fp)
TestHelper.assert_equal(2, mat.tn)
TestHelper.assert_equal(1, mat.fn)
TestHelper.assert_equal(5, mat.total)

metrics = MLPEngine::Evaluation::Metrics.new(mat)
# Acurácia: (1 + 2) / 5 = 3/5 = 0.60
TestHelper.assert_in_delta(0.60, metrics.accuracy, 1e-6)
# Precisão: TP / (TP + FP) = 1 / (1 + 1) = 0.50
TestHelper.assert_in_delta(0.50, metrics.precision, 1e-6)
# Recall: TP / (TP + FN) = 1 / (1 + 1) = 0.50
TestHelper.assert_in_delta(0.50, metrics.recall, 1e-6)
# F1-Score: 2 * (0.5 * 0.5) / (0.5 + 0.5) = 0.50
TestHelper.assert_in_delta(0.50, metrics.f1_score, 1e-6)
# Especificidade: TN / (TN + FP) = 2 / (2 + 1) = 2/3 = 0.666667
TestHelper.assert_in_delta(2.0 / 3.0, metrics.specificity, 1e-6)

# 2. Proteção contra divisão por zero quando nenhum positivo é previsto
zero_pred = [0.1, 0.1, 0.1, 0.1, 0.1]
mat_zero = MLPEngine::Evaluation::ConfusionMatrix.new(actuals, zero_pred, 0.5)
metrics_zero = MLPEngine::Evaluation::Metrics.new(mat_zero)
TestHelper.assert_equal(0.0, metrics_zero.precision, "Precisão com TP+FP=0 deve ser 0.0 de forma segura")
TestHelper.assert_equal(0.0, metrics_zero.recall, "Recall sem TP deve ser 0.0 de forma segura")
TestHelper.assert_equal(0.0, metrics_zero.f1_score, "F1-Score sem precisão/recall deve ser 0.0")

# 3. Teste de Calibração de Threshold
tuner = MLPEngine::Evaluation::ThresholdTuner.new(actuals, predictions, start_th: 0.1, end_th: 0.9, step: 0.1)
TestHelper.assert(!tuner.results.empty?, "Varredura deve produzir resultados")
TestHelper.assert(tuner.best_threshold >= 0.1 && tuner.best_threshold <= 0.9, "Melhor threshold dentro do intervalo")
TestHelper.assert(tuner.best_metrics.f1_score >= metrics.f1_score, "Threshold ótimo deve ter F1 >= threshold padrão")

TestHelper.runner.summary || exit(1)
