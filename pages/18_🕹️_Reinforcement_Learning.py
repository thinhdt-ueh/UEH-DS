from __future__ import annotations

import streamlit as st

from core.branding import page_header, render_footer
from core.i18n import t
from core.results import render_result
from models.ml_reinforcement import run_dqn, run_multi_armed_bandit, run_q_learning, run_sarsa

page_header("🕹️ Reinforcement Learning", "🕹️ Học Tăng cường")
st.caption(
    t(
        "Reinforcement learning doesn't operate on an uploaded dataset — an agent learns by trial and error in an environment. These pages train an agent on a small custom GridWorld (reach the goal G, avoid pits X) and report the reward curve as the evaluation metric.",
        "Học tăng cường không hoạt động trên dữ liệu tải lên — một agent học thông qua thử-sai trong một môi trường. Các mục này huấn luyện agent trên một GridWorld tự tạo nhỏ (đến đích G, tránh hố X) và báo cáo đường cong phần thưởng như chỉ số đánh giá.",
    )
)

tab_q, tab_sarsa, tab_dqn, tab_bandit = st.tabs(["Q-Learning", "SARSA", "DQN", t("Multi-Armed Bandit", "Bandit Nhiều Cánh tay")])

with tab_q:
    st.subheader(t("Q-Learning (tabular)", "Q-Learning (dạng bảng)"))
    c1, c2, c3 = st.columns(3)
    grid_size = c1.slider(t("Grid size", "Kích thước lưới"), 4, 10, 5, key="ql_grid")
    n_pits = c2.slider(t("Number of pits", "Số hố"), 0, 5, 2, key="ql_pits")
    n_episodes = c3.slider(t("Training episodes", "Số episode huấn luyện"), 100, 2000, 500, step=100, key="ql_episodes")
    c4, c5, c6 = st.columns(3)
    alpha = c4.slider(t("Learning rate (alpha)", "Tốc độ học (alpha)"), 0.01, 1.0, 0.1, key="ql_alpha")
    gamma = c5.slider(t("Discount factor (gamma)", "Hệ số chiết khấu (gamma)"), 0.5, 0.999, 0.95, key="ql_gamma")
    epsilon = c6.slider(t("Exploration rate (epsilon)", "Tỷ lệ khám phá (epsilon)"), 0.0, 1.0, 0.2, key="ql_epsilon")
    if st.button(t("Train Q-Learning agent", "Huấn luyện agent Q-Learning"), key="run_ql"):
        render_result(run_q_learning(grid_size=grid_size, n_pits=n_pits, n_episodes=n_episodes, alpha=alpha, gamma=gamma, epsilon=epsilon))

with tab_sarsa:
    st.subheader("SARSA")
    st.caption(
        t(
            "On-policy alternative to Q-Learning — learns the value of the policy it actually follows (including exploration), which tends to produce safer paths around penalty states.",
            "Phương án thay thế Q-Learning theo kiểu on-policy — học giá trị của chính chính sách đang theo (kể cả phần khám phá), thường cho đường đi an toàn hơn quanh các trạng thái bị phạt.",
        )
    )
    c1, c2, c3 = st.columns(3)
    grid_size_s = c1.slider(t("Grid size", "Kích thước lưới"), 4, 10, 5, key="sarsa_grid")
    n_pits_s = c2.slider(t("Number of pits", "Số hố"), 0, 5, 2, key="sarsa_pits")
    n_episodes_s = c3.slider(t("Training episodes", "Số episode huấn luyện"), 100, 2000, 500, step=100, key="sarsa_episodes")
    c4, c5, c6 = st.columns(3)
    alpha_s = c4.slider(t("Learning rate (alpha)", "Tốc độ học (alpha)"), 0.01, 1.0, 0.1, key="sarsa_alpha")
    gamma_s = c5.slider(t("Discount factor (gamma)", "Hệ số chiết khấu (gamma)"), 0.5, 0.999, 0.95, key="sarsa_gamma")
    epsilon_s = c6.slider(t("Exploration rate (epsilon)", "Tỷ lệ khám phá (epsilon)"), 0.0, 1.0, 0.2, key="sarsa_epsilon")
    if st.button(t("Train SARSA agent", "Huấn luyện agent SARSA"), key="run_sarsa"):
        render_result(run_sarsa(grid_size=grid_size_s, n_pits=n_pits_s, n_episodes=n_episodes_s, alpha=alpha_s, gamma=gamma_s, epsilon=epsilon_s))

with tab_dqn:
    st.subheader(t("DQN (simplified)", "DQN (đơn giản hóa)"))
    st.caption(
        t(
            "Custom simplified implementation — a small neural network (scikit-learn MLPRegressor) approximates Q-values via experience replay. No target network / prioritized replay.",
            "Cài đặt tự xây dựng, đơn giản hóa — một mạng nơ-ron nhỏ (MLPRegressor của scikit-learn) xấp xỉ giá trị Q qua experience replay. Không có target network / prioritized replay.",
        )
    )
    c1, c2, c3 = st.columns(3)
    grid_size_d = c1.slider(t("Grid size", "Kích thước lưới"), 4, 10, 5, key="dqn_grid")
    n_pits_d = c2.slider(t("Number of pits", "Số hố"), 0, 5, 2, key="dqn_pits")
    n_episodes_d = c3.slider(t("Training episodes", "Số episode huấn luyện"), 50, 1000, 300, step=50, key="dqn_episodes")
    c4, c5 = st.columns(2)
    gamma_d = c4.slider(t("Discount factor (gamma)", "Hệ số chiết khấu (gamma)"), 0.5, 0.999, 0.95, key="dqn_gamma")
    batch_size = c5.slider(t("Replay batch size", "Kích thước batch replay"), 8, 128, 32, step=8, key="dqn_batch")
    if st.button(t("Train DQN agent", "Huấn luyện agent DQN"), key="run_dqn"):
        render_result(run_dqn(grid_size=grid_size_d, n_pits=n_pits_d, n_episodes=n_episodes_d, gamma=gamma_d, batch_size=batch_size))

with tab_bandit:
    st.subheader(t("Multi-Armed Bandit", "Bandit Nhiều Cánh tay"))
    st.caption(
        t(
            "K arms with unknown, fixed reward probabilities (e.g. trading strategies / ad variants / A-B test arms) — compares three classic exploration strategies via cumulative regret.",
            "K cánh tay với xác suất thưởng cố định, chưa biết (vd: chiến lược giao dịch / phiên bản quảng cáo / các nhánh A-B test) — so sánh ba chiến lược khám phá kinh điển qua regret tích lũy.",
        )
    )
    c1, c2 = st.columns(2)
    n_arms = c1.slider(t("Number of arms", "Số cánh tay"), 2, 15, 5, key="bandit_arms")
    n_rounds = c2.slider(t("Number of rounds", "Số vòng"), 100, 5000, 1000, step=100, key="bandit_rounds")
    strategy = st.selectbox(t("Strategy", "Chiến lược"), ["Epsilon-Greedy", "UCB", "Thompson Sampling"], key="bandit_strategy")
    c3, c4 = st.columns(2)
    epsilon_b = c3.slider(t("Epsilon (Epsilon-Greedy only)", "Epsilon (chỉ dùng cho Epsilon-Greedy)"), 0.01, 0.5, 0.1, key="bandit_epsilon", disabled=(strategy != "Epsilon-Greedy"))
    ucb_c = c4.slider(t("Confidence width c (UCB only)", "Độ rộng tin cậy c (chỉ dùng cho UCB)"), 0.5, 5.0, 2.0, key="bandit_ucb_c", disabled=(strategy != "UCB"))
    if st.button(t("Run Multi-Armed Bandit", "Chạy Bandit Nhiều Cánh tay"), key="run_bandit"):
        render_result(run_multi_armed_bandit(n_arms=n_arms, n_rounds=n_rounds, strategy=strategy, epsilon=epsilon_b, ucb_c=ucb_c))

render_footer()
