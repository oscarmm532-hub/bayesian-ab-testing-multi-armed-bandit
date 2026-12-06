import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from bayesian_bandit import (
    evaluate_bayesian_ab_test,
    simulate_thompson_sampling_vs_ab,
)

st.set_page_config(
    page_title="Bayesian A/B & Multi-Armed Bandit", page_icon="🎲", layout="wide"
)

st.title("🎲 Bayesian A/B Testing & Multi-Armed Bandit Engine")
st.markdown(
    "Probabilistic experimentation framework built with **Python**, **SciPy**,"
    " and **Streamlit** comparing **Beta-Binomial Bayesian Inference** against"
    " **Thompson Sampling** dynamic traffic allocation."
)

tab1, tab2 = st.tabs([
    "1. Bayesian A/B Test (Beta-Binomial & Expected Loss)",
    "2. Multi-Armed Bandit Simulator (Thompson Sampling vs. Static A/B)",
])

# --- TAB 1: BAYESIAN A/B TEST ---
with tab1:
  col_in, col_out = st.columns([1, 1.45])

  with col_in:
    st.subheader("Observed Funnel Data")
    n_a = st.number_input("Control Visitors (A)", min_value=50, value=6000, step=250)
    conv_a = st.number_input("Control Conversions (A)", min_value=1, value=720, step=20)
    n_b = st.number_input("Variant Visitors (B)", min_value=50, value=6000, step=250)
    conv_b = st.number_input("Variant Conversions (B)", min_value=1, value=810, step=20)
    loss_threshold = st.slider(
        "Risk Tolerance Threshold (Max Expected Loss %)",
        min_value=0.05,
        max_value=1.00,
        value=0.20,
        step=0.05,
    )

  with col_out:
    if conv_a > n_a or conv_b > n_b:
      st.error("Conversions cannot exceed total visitors.")
    else:
      res = evaluate_bayesian_ab_test(n_a, conv_a, n_b, conv_b)

      m1, m2, m3, m4 = st.columns(4)
      m1.metric("Posterior Mean (A)", f"{res['mean_a']*100:.2f}%")
      m2.metric(
          "Posterior Mean (B)",
          f"{res['mean_b']*100:.2f}%",
          f"{res['rel_lift_median']:+.2f}% median lift",
      )
      m3.metric("P(B > A)", f"{res['prob_b_beats_a']*100:.1f}%")
      m4.metric("Expected Loss (Deploy B)", f"{res['expected_loss_b']*100:.3f}%")

      if res["expected_loss_b"] * 100 <= loss_threshold and res["prob_b_beats_a"] > 0.90:
        st.success(
            f"**Deploy Variant B** — Probability of beating Control is"
            f" **{res['prob_b_beats_a']*100:.1f}%** and Expected Loss"
            f" (**{res['expected_loss_b']*100:.3f}%**) is below your"
            f" {loss_threshold:.2f}% risk cap. 95% Credible Interval for lift:"
            f" **[{res['ci_low']:+.2f}%, {res['ci_high']:+.2f}%]**."
        )
      elif res["expected_loss_a"] * 100 <= loss_threshold and res["prob_a_beats_b"] > 0.90:
        st.warning(
            f"**Keep Control A** — Control outperforms Variant B with"
            f" **{res['prob_a_beats_b']*100:.1f}%** posterior probability."
        )
      else:
        st.info(
            f"**Continue Collecting Data** — Expected Loss of deploying B is"
            f" **{res['expected_loss_b']*100:.3f}%** (above your"
            f" {loss_threshold:.2f}% risk threshold). 95% Credible Interval:"
            f" **[{res['ci_low']:+.2f}%, {res['ci_high']:+.2f}%]**."
        )

      # Curvas de densidad posterior Beta
      fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
      std_a = np.sqrt(
          (res["alpha_a"] * res["beta_a"])
          / ((res["alpha_a"] + res["beta_a"]) ** 2 * (res["alpha_a"] + res["beta_a"] + 1))
      )
      std_b = np.sqrt(
          (res["alpha_b"] * res["beta_b"])
          / ((res["alpha_b"] + res["beta_b"]) ** 2 * (res["alpha_b"] + res["beta_b"] + 1))
      )
      x_min = max(0.001, min(res["mean_a"] - 4.5 * std_a, res["mean_b"] - 4.5 * std_b))
      x_max = min(0.999, max(res["mean_a"] + 4.5 * std_a, res["mean_b"] + 4.5 * std_b))
      x = np.linspace(x_min, x_max, 400)

      pdf_a = stats.beta.pdf(x, res["alpha_a"], res["beta_a"])
      pdf_b = stats.beta.pdf(x, res["alpha_b"], res["beta_b"])

      ax.plot(x * 100, pdf_a, label=f"Control Posterior Beta({int(res['alpha_a'])}, {int(res['beta_a'])})", color="#475569", linewidth=2)
      ax.fill_between(x * 100, pdf_a, color="#94a3b8", alpha=0.25)
      ax.plot(x * 100, pdf_b, label=f"Variant Posterior Beta({int(res['alpha_b'])}, {int(res['beta_b'])})", color="#2563eb", linewidth=2)
      ax.fill_between(x * 100, pdf_b, color="#93c5fd", alpha=0.35)

      ax.set_xlabel("True Conversion Rate (%)")
      ax.set_ylabel("Posterior Density")
      ax.set_title("Bayesian Posterior Distributions (Beta-Binomial)", fontsize=11, fontweight="bold")
      ax.grid(True, linestyle="--", alpha=0.4)
      ax.legend()
      plt.tight_layout()
      st.pyplot(fig)

# --- TAB 2: THOMPSON SAMPLING BANDIT ---
with tab2:
  st.subheader("Exploration vs. Exploitation Simulation (3 Variants)")
  s1, s2, s3, s4 = st.columns(4)
  r1 = s1.slider("Variant 1 True CR (%)", 2.0, 25.0, 10.0, 0.5)
  r2 = s2.slider("Variant 2 True CR (%)", 2.0, 25.0, 12.0, 0.5)
  r3 = s3.slider("Variant 3 True CR (%)", 2.0, 25.0, 14.5, 0.5)
  total_vis = s4.selectbox("Simulated Visitors", [3000, 6000, 10000], index=1)

  hist_df, b_summary = simulate_thompson_sampling_vs_ab(
      [r1 / 100.0, r2 / 100.0, r3 / 100.0], n_visitors=total_vis
  )

  bm1, bm2, bm3 = st.columns(3)
  bm1.metric(
      "Thompson Sampling Conversions",
      f"{b_summary['ts_conversions']:,}",
      f"{b_summary['extra_conversions']:+d} vs. Static A/B",
  )
  bm2.metric(
      "Cumulative Regret (Thompson)",
      f"{b_summary['final_ts_regret']} lost conv.",
      f"vs. {b_summary['final_ab_regret']} in Static A/B",
      delta_color="inverse",
  )
  bm3.metric(
      "Final Traffic Allocation",
      f"{b_summary['final_shares'][0]}% / {b_summary['final_shares'][1]}% / {b_summary['final_shares'][2]}%",
  )

  c_left, c_right = st.columns(2)
  with c_left:
    fig1, ax1 = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax1.plot(hist_df["visitors"], hist_df["ab_regret"], label="Static Equal A/B/n Split", color="#dc2626", linestyle="--", linewidth=2)
    ax1.plot(hist_df["visitors"], hist_df["ts_regret"], label="Thompson Sampling Bandit", color="#16a34a", linewidth=2.2)
    ax1.set_xlabel("Total Visitors")
    ax1.set_ylabel("Cumulative Opportunity Regret")
    ax1.set_title("Cumulative Regret Comparison (Lower is Better)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()
    plt.tight_layout()
    st.pyplot(fig1)

  with c_right:
    fig2, ax2 = plt.subplots(figsize=(6.2, 3.8), dpi=150)
    ax2.plot(hist_df["visitors"], hist_df["arm_1_share"], label=f"Variant 1 ({r1}%)", linewidth=1.8)
    ax2.plot(hist_df["visitors"], hist_df["arm_2_share"], label=f"Variant 2 ({r2}%)", linewidth=1.8)
    ax2.plot(hist_df["visitors"], hist_df["arm_3_share"], label=f"Variant 3 ({r3}%)", linewidth=2.2)
    ax2.set_xlabel("Total Visitors")
    ax2.set_ylabel("Cumulative Traffic Share (%)")
    ax2.set_title("Dynamic Traffic Shift Toward Winning Variant", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()
    plt.tight_layout()
    st.pyplot(fig2)
