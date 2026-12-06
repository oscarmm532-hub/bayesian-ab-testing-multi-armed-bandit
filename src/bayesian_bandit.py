import numpy as np
import pandas as pd
from scipy import stats


def evaluate_bayesian_ab_test(
    n_a: int,
    conv_a: int,
    n_b: int,
    conv_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_samples: int = 100_000,
):
  """Inferencia Bayesiana Beta-Binomial con cálculo de probabilidad de victoria y Expected Loss."""
  rng = np.random.default_rng(42)

  # Parámetros posteriores conjugados Beta(alpha + éxitos, beta + fracasos)
  alpha_a = prior_alpha + conv_a
  beta_a = prior_beta + (n_a - conv_a)

  alpha_b = prior_alpha + conv_b
  beta_b = prior_beta + (n_b - conv_b)

  # Muestreo Monte Carlo desde las distribuciones posteriores
  samples_a = rng.beta(alpha_a, beta_a, size=n_samples)
  samples_b = rng.beta(alpha_b, beta_b, size=n_samples)

  prob_b_beats_a = float(np.mean(samples_b > samples_a))
  prob_a_beats_b = 1.0 - prob_b_beats_a

  # Pérdida esperada (Expected Loss) al elegir una variante si en realidad es inferior
  expected_loss_choosing_b = float(np.mean(np.maximum(samples_a - samples_b, 0.0)))
  expected_loss_choosing_a = float(np.mean(np.maximum(samples_b - samples_a, 0.0)))

  # Intervalo de credibilidad al 95% para el lift relativo
  rel_lift_samples = (samples_b - samples_a) / np.maximum(samples_a, 1e-8)
  ci_low, ci_high = np.percentile(rel_lift_samples * 100, [2.5, 97.5])

  return {
      "alpha_a": alpha_a,
      "beta_a": beta_a,
      "alpha_b": alpha_b,
      "beta_b": beta_b,
      "mean_a": alpha_a / (alpha_a + beta_a),
      "mean_b": alpha_b / (alpha_b + beta_b),
      "prob_b_beats_a": prob_b_beats_a,
      "prob_a_beats_b": prob_a_beats_b,
      "expected_loss_b": expected_loss_choosing_b,
      "expected_loss_a": expected_loss_choosing_a,
      "rel_lift_median": float(np.median(rel_lift_samples) * 100),
      "ci_low": float(ci_low),
      "ci_high": float(ci_high),
  }


def simulate_thompson_sampling_vs_ab(
    true_rates: list[float],
    n_visitors: int = 5000,
    batch_size: int = 25,
    seed: int = 42,
):
  """Compara Thompson Sampling (Multi-Armed Bandit) contra asignación estática uniforme."""
  rng = np.random.default_rng(seed)
  n_arms = len(true_rates)
  best_rate = max(true_rates)

  # Parámetros Beta iniciales para Thompson Sampling
  alphas = np.ones(n_arms)
  betas = np.ones(n_arms)

  ts_cum_regret = []
  ab_cum_regret = []
  ts_allocations = np.zeros((n_visitors // batch_size, n_arms))

  cum_regret_ts = 0.0
  cum_regret_ab = 0.0
  ts_total_conversions = 0
  ab_total_conversions = 0

  n_steps = n_visitors // batch_size

  for step in range(n_steps):
    # 1. Thompson Sampling: muestrear cada brazo y asignar el lote al mejor posterior
    theta_samples = rng.beta(alphas, betas)
    chosen_arm = int(np.argmax(theta_samples))

    rewards_ts = rng.binomial(1, true_rates[chosen_arm], size=batch_size)
    alphas[chosen_arm] += np.sum(rewards_ts)
    betas[chosen_arm] += batch_size - np.sum(rewards_ts)

    ts_total_conversions += int(np.sum(rewards_ts))
    cum_regret_ts += batch_size * (best_rate - true_rates[chosen_arm])
    ts_cum_regret.append(cum_regret_ts)

    # Guardar proporción acumulada de tráfico asignado a cada brazo
    total_pulls = (alphas + betas) - 2.0
    ts_allocations[step] = total_pulls / np.maximum(np.sum(total_pulls), 1.0)

    # 2. A/B/n Estático: reparto equitativo uniforme en cada lote
    ab_arms = rng.integers(0, n_arms, size=batch_size)
    for arm in ab_arms:
      reward_ab = rng.binomial(1, true_rates[arm])
      ab_total_conversions += int(reward_ab)
      cum_regret_ab += best_rate - true_rates[arm]
    ab_cum_regret.append(cum_regret_ab)

  steps_axis = np.arange(1, n_steps + 1) * batch_size
  history_df = pd.DataFrame({
      "visitors": steps_axis,
      "ts_regret": ts_cum_regret,
      "ab_regret": ab_cum_regret,
  })
  for i in range(n_arms):
    history_df[f"arm_{i+1}_share"] = ts_allocations[:, i] * 100

  summary = {
      "ts_conversions": ts_total_conversions,
      "ab_conversions": ab_total_conversions,
      "extra_conversions": ts_total_conversions - ab_total_conversions,
      "final_ts_regret": round(cum_regret_ts, 1),
      "final_ab_regret": round(cum_regret_ab, 1),
      "final_shares": (ts_allocations[-1] * 100).round(1).tolist(),
  }

  return history_df, summary


if __name__ == "__main__":
  bayes_res = evaluate_bayesian_ab_test(8000, 960, 8000, 1064)
  print("Bayesian A/B Inference:", bayes_res)
  _, bandit_summary = simulate_thompson_sampling_vs_ab([0.10, 0.12, 0.145], n_visitors=5000)
  print("Thompson Sampling Summary:", bandit_summary)
