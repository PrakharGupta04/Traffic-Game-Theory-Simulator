
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from game_theory import (
    compute_wardrop_ue, compute_system_optimal,
    avg_travel_time, total_system_cost,
    run_all_scenarios, SignalController,
    ROUTES_BASE, ROUTES_BRAESS, EDGES_BASE, EDGE_BRAESS,
    route_travel_time, travel_time,
)
from visualisation import (
    draw_network,
    draw_plotly_network_animation,
    draw_live_tt_chart,
    draw_route_distribution,
    draw_braess_comparison, draw_coop_vs_selfish,
    draw_scenario_table, draw_rl_rewards,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Game Theory Simulator",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.metric-card {
    background: linear-gradient(135deg,#1a1f2e,#0f1117);
    border: 1px solid #334155; border-radius: 12px;
    padding: 16px 20px; margin: 5px 0; text-align: center;
}
.metric-value { font-size: 1.9rem; font-weight: 700; color: #6366f1; }
.metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing:.06em; }

.nash-yes { background:#166534; color:#bbf7d0; padding:5px 14px;
            border-radius:18px; font-weight:700; font-size:0.85rem; }
.nash-no  { background:#7f1d1d; color:#fecaca; padding:5px 14px;
            border-radius:18px; font-weight:700; font-size:0.85rem; }

.demo-step-box {
    background: linear-gradient(135deg,#1e3a5f,#1a1f2e);
    border: 1px solid #6366f1; border-radius: 10px;
    padding: 14px 18px; margin: 10px 0;
}
.demo-step-title { color: #a5b4fc; font-weight: 700; font-size: 1.05rem; }
.demo-step-body  { color: #e2e8f0; font-size: 0.92rem; margin-top: 5px; line-height: 1.55; }
.demo-step-insight { color: #fbbf24; font-size: 0.85rem;
                     margin-top: 8px; font-style: italic; }

h1 { background: linear-gradient(90deg,#6366f1,#22d3ee);
     -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# GUIDED DEMO STEPS
# Each step is a dict that fully specifies simulation state + narration.
# ══════════════════════════════════════════════════════════════════════════════
DEMO_STEPS = [
    dict(
        label       = "1. Baseline",
        step_label  = "Baseline",
        n_cars      = 20,
        selfish     = True,
        braess      = False,
        title       = "Step 1 — Baseline: Low Traffic, Selfish Routing",
        narration   = (
            "20 cars enter the network. Each driver picks whichever route "
            "looks fastest at the moment — purely selfish."
        ),
        insight     = (
            "With few cars the two routes (Upper A→B→D and Lower A→C→D) "
            "are lightly loaded. Travel time is close to free-flow."
        ),
    ),
    dict(
        label       = "2. Congestion builds",
        step_label  = "Congestion",
        n_cars      = 60,
        selfish     = True,
        braess      = False,
        title       = "Step 2 — Congestion Builds: More Cars, Same Selfishness",
        narration   = (
            "Traffic triples to 60 cars. Selfish drivers still pick the "
            "shortest-looking route — but congestion is rising fast."
        ),
        insight     = (
            "Notice the edge colours shifting toward yellow/red. "
            "Each new car slightly worsens travel time for everyone already on that road. "
            "This 'externality' is what selfish drivers ignore."
        ),
    ),
    dict(
        label       = "3. Nash Equilibrium",
        step_label  = "Nash EQ",
        n_cars      = 80,
        selfish     = True,
        braess      = False,
        title       = "Step 3 — Nash Equilibrium: No One Can Do Better Alone",
        narration   = (
            "At 80 cars the system reaches Nash Equilibrium. "
            "Both routes have equal travel time — no driver can reduce "
            "their commute by switching routes unilaterally."
        ),
        insight     = (
            "Nash Equilibrium is individually stable but NOT socially optimal. "
            "The total travel time is higher than what a cooperative system would achieve."
        ),
    ),
    dict(
        label       = "4. Braess Paradox",
        step_label  = "Braess!",
        n_cars      = 50,
        selfish     = True,
        braess      = True,
        title       = "Step 4 — Braess's Paradox: A New Road Makes Things Worse!",
        narration   = (
            "A shortcut road B→C is added (near-zero travel time). "
            "Every selfish driver now prefers A→B→C→D. "
            "Watch what happens to YOUR travel time (magenta dot)."
        ),
        insight     = (
            "Average travel time INCREASES compared to the previous step. "
            "Adding a road made the network worse — this is Braess's Paradox. "
            "It happens in real cities: Seoul removed a highway in 2002 and traffic improved."
        ),
    ),
    dict(
        label       = "5. Cooperative Fix",
        step_label  = "Cooperative",
        n_cars      = 50,
        selfish     = False,
        braess      = True,
        title       = "Step 5 — Cooperative Routing: Central Planner to the Rescue",
        narration   = (
            "A GPS/traffic authority now assigns routes to minimise total system cost. "
            "Some drivers are asked to take a 'slower' route for the common good."
        ),
        insight     = (
            "Travel time drops back to the pre-Braess level even with the extra road. "
            "Cooperative routing avoids the Braess trap. This is System Optimal routing."
        ),
    ),
    dict(
        label       = "6. Scale up",
        step_label  = "Scale-up",
        n_cars      = 100,
        selfish     = False,
        braess      = False,
        title       = "Step 6 — Scale Up: Cooperation Holds Under High Demand",
        narration   = (
            "100 cars, cooperative routing, no Braess edge. "
            "The system planner distributes load efficiently across both routes."
        ),
        insight     = (
            "Even under heavy demand, cooperative routing keeps travel times "
            "lower than the selfish equilibrium would produce. "
            "The Price of Anarchy measures this gap."
        ),
    ),
]


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════
def _init_state():
    defaults = dict(
        guided_mode   = False,
        demo_step     = 0,
        tick          = 0,
        tt_history    = [],      # list of dicts for live chart
        # manual-mode params
        n_cars        = 50,
        is_selfish    = True,
        braess_on     = False,
        rl_on         = False,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()
ss = st.session_state


# ══════════════════════════════════════════════════════════════════════════════
# COMPUTE FLOWS  (cached; guided mode overrides manual params)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=10)
def get_flows(n_cars, is_selfish, braess):
    if is_selfish:
        rf, ef, nash = compute_wardrop_ue(n_cars, braess)
    else:
        rf, ef = compute_system_optimal(n_cars, braess)
        nash   = False
    return rf, ef, nash


def _active_params():
    """Return (n_cars, is_selfish, braess) from guided step or manual controls."""
    if ss.guided_mode and 0 <= ss.demo_step < len(DEMO_STEPS):
        s = DEMO_STEPS[ss.demo_step]
        return s["n_cars"], s["selfish"], s["braess"]
    return ss.n_cars, ss.is_selfish, ss.braess_on


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🚦 Controls")
    st.divider()

    # ── Guided Demo toggle ──
    guided = st.toggle("🎬 Guided Demo Mode", value=ss.guided_mode, key="guided_toggle")
    if guided != ss.guided_mode:
        ss.guided_mode  = guided
        ss.demo_step    = 0
        ss.tt_history   = []
        ss.tick         = 0
        st.rerun()

    if ss.guided_mode:
        st.caption("Demo mode controls all parameters automatically.")
        st.markdown(f"**Step {ss.demo_step+1} / {len(DEMO_STEPS)}**")

        col_prev, col_next = st.columns(2)
        with col_prev:
            if st.button("◀ Prev", disabled=(ss.demo_step == 0)):
                ss.demo_step -= 1
                ss.tick = 0
                st.rerun()
        with col_next:
            if st.button("Next ▶", disabled=(ss.demo_step == len(DEMO_STEPS)-1)):
                ss.demo_step += 1
                ss.tick = 0
                st.rerun()

        if st.button("↺ Restart"):
            ss.demo_step  = 0
            ss.tt_history = []
            ss.tick       = 0
            st.rerun()

        # Step overview
        st.markdown("**Steps**")
        for i, step in enumerate(DEMO_STEPS):
            prefix = "▶ " if i == ss.demo_step else ("✓ " if i < ss.demo_step else "  ")
            color  = "#a5b4fc" if i == ss.demo_step else ("#22c55e" if i < ss.demo_step else "#64748b")
            st.markdown(f"<span style='color:{color};font-size:0.82rem'>{prefix}{step['label']}</span>",
                        unsafe_allow_html=True)

    else:
        st.markdown("**Manual Controls**")
        ss.n_cars     = st.slider("🚗 Number of Cars", 10, 150, ss.n_cars, 5)
        route_opt     = st.radio("🧠 Routing Strategy",
                                  ["Selfish (Nash Equilibrium)", "Cooperative (System Optimal)"],
                                  index=0 if ss.is_selfish else 1)
        ss.is_selfish = route_opt.startswith("Selfish")
        ss.braess_on  = st.toggle("🔀 Braess Edge (B→C)", value=ss.braess_on)
        ss.rl_on      = st.toggle("🤖 RL Signal Controller", value=ss.rl_on)

    st.divider()
    st.caption("**Nash EQ**: No driver can gain by switching routes alone.")
    st.caption("**Braess**: Adding a road can worsen travel time.")
    st.caption("**Cooperative**: Central planner minimises total delay.")


# ══════════════════════════════════════════════════════════════════════════════
# RESOLVE ACTIVE STATE
# ══════════════════════════════════════════════════════════════════════════════
n_cars, is_selfish, braess_on = _active_params()
route_flows, edge_flows, nash = get_flows(n_cars, is_selfish, braess_on)
avg_tt   = avg_travel_time(route_flows, edge_flows, braess_on)
sys_cost = total_system_cost(route_flows, edge_flows, braess_on)
routes   = ROUTES_BRAESS if braess_on else ROUTES_BASE
edges    = {**EDGES_BASE, **(EDGE_BRAESS if braess_on else {})}
rtt      = {r: route_travel_time(edge_flows, routes[r], edges) for r in routes}

# Update tt_history for live chart (deduplicate by demo step label)
if ss.guided_mode:
    step_info = DEMO_STEPS[ss.demo_step]
    entry = dict(
        step_label = step_info["step_label"],
        avg_tt     = avg_tt,
        mode       = "selfish" if is_selfish else "cooperative",
        braess     = braess_on,
    )
    if not ss.tt_history or ss.tt_history[-1]["step_label"] != entry["step_label"]:
        ss.tt_history.append(entry)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE TITLE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("# 🚦 Traffic Game Theory Simulator")
st.caption("Nash Equilibrium · Braess's Paradox · Cooperative vs Selfish Routing · RL Control")


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_demo, tab_insights, tab_rl = st.tabs([
    "🎬 Demo",
    "📊 Insights",
    "🤖 RL Controller",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1  —  DEMO
# ─────────────────────────────────────────────────────────────────────────────
with tab_demo:

    # ── KPI row ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)

    k1.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{avg_tt:.1f}</div>
        <div class="metric-label">Avg Travel Time (min)</div>
    </div>""", unsafe_allow_html=True)

    k2.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{sys_cost:.0f}</div>
        <div class="metric-label">Total System Cost</div>
    </div>""", unsafe_allow_html=True)

    k3.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{n_cars}</div>
        <div class="metric-label">Cars in Network</div>
    </div>""", unsafe_allow_html=True)

    badge = '<span class="nash-yes">Nash EQ Reached</span>' if nash \
        else '<span class="nash-no">Not at Nash EQ</span>'
    k4.markdown(f"""
    <div class="metric-card">
        <div style="margin-top:8px;">{badge}</div>
        <div class="metric-label" style="margin-top:6px;">Equilibrium Status</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Guided step narration ─────────────────────────────────────────────────
    if ss.guided_mode:
        step = DEMO_STEPS[ss.demo_step]
        st.markdown(f"""
        <div class="demo-step-box">
            <div class="demo-step-title">{step['title']}</div>
            <div class="demo-step-body">{step['narration']}</div>
            <div class="demo-step-insight">💡 {step['insight']}</div>
        </div>""", unsafe_allow_html=True)

    # ── Network + Route details ───────────────────────────────────────────────
    net_col, info_col = st.columns([3, 2])

    with net_col:
        # Animated network (tick-based)
        mode_lbl   = "Selfish (Nash UE)" if is_selfish else "Cooperative (System Opt)"
        braess_lbl = "  ·  Braess Edge ON" if braess_on else ""
        anim_title = f"{mode_lbl}{braess_lbl}"

        fig_anim = draw_plotly_network_animation(
            edge_flows=edge_flows,
            route_flows=route_flows,
            steps=25,
            braess=braess_on
        )
        # net_placeholder = st.empty()
        st.plotly_chart(fig_anim, use_container_width=True)

    with info_col:
        st.markdown("**Route Status**")
        for r, flow in route_flows.items():
            pct   = 100 * flow / max(n_cars, 1)
            tt_r  = rtt[r]
            st.markdown(f"**{r}**")
            st.progress(int(pct),
                        text=f"{flow:.0f} cars ({pct:.1f}%)  ·  {tt_r:.1f} min")

        st.markdown("---")
        st.markdown("**Edge Congestion**")
        for eid, edata in edges.items():
            flow  = edge_flows.get(eid, 0)
            if edata["cap"] < 1.0:
                icon = "🟢" if flow < 30 else ("🟡" if flow < 70 else "🔴")
            else:
                ratio = flow / edata["cap"]
                icon  = "🟢" if ratio < 0.4 else ("🟡" if ratio < 0.7 else "🔴")
            tt_e = travel_time(flow, edata)
            st.markdown(f"{icon} **{eid}**: {flow:.0f} cars  ·  {tt_e:.1f} min")

        # Nash insight box
        if is_selfish and len(rtt) >= 2:
            used_tts = [t for r, t in rtt.items() if route_flows.get(r, 0) > 0.5]
            if used_tts and (max(used_tts) - min(used_tts)) < 1.0:
                st.success(
                    f"**Nash EQ confirmed.** All used routes: {used_tts[0]:.1f} min. "
                    "No driver can improve by switching."
                )

    st.markdown("---")
    st.markdown("### 🧍 Your Decision (Micro Level)")
    st.info(f"""
        You chose the route that currently looks fastest.
           But so did many other drivers.
           👉 Your travel time: **{avg_tt:.1f} min**
        """)
    
    st.markdown("### 🌍 System Effect (Macro Level)")
    st.warning(f"""
               Total cars in system: **{n_cars}**
               As more drivers choose the same route:
               - congestion increases
               - travel time increases for everyone
               👉 System average travel time: **{avg_tt:.1f} min**
            """)

    # ── Live travel-time chart ────────────────────────────────────────────────
    st.markdown("---")
    fig_live = draw_live_tt_chart(ss.tt_history if ss.guided_mode else [])
    st.pyplot(fig_live, use_container_width=True)
    plt.close(fig_live)

    if not ss.guided_mode:
        st.caption(
            "Switch to **Guided Demo Mode** (sidebar) to see the live chart "
            "trace congestion building step-by-step."
        )

    
# ─────────────────────────────────────────────────────────────────────────────
# TAB 2  —  INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_insights:
    st.subheader("📊 Insights — Side-by-Side Comparisons")

    # ── Section A: Braess comparison ─────────────────────────────────────────
    st.markdown("### ⚡ Braess's Paradox")
    st.markdown(
        "The chart below shows avg travel time **with** vs **without** the B→C shortcut "
        "across all traffic volumes. The **red shaded region** is where adding the road "
        "actually makes things worse."
    )
    fig_bcomp = draw_braess_comparison(list(range(10, 101, 5)))
    st.pyplot(fig_bcomp, use_container_width=True)
    plt.close(fig_bcomp)

    # Side-by-side static networks
    ba_col, bb_col = st.columns(2)
    with ba_col:
        rf_nb, ef_nb, _ = compute_wardrop_ue(n_cars, braess=False)
        fig_nb = draw_network(rf_nb, ef_nb, braess=False,
                              title=f"WITHOUT Braess Edge  ({n_cars} cars)")
        st.pyplot(fig_nb, use_container_width=True); plt.close(fig_nb)
        att_nb = avg_travel_time(rf_nb, ef_nb, False)
        st.metric("Avg Travel Time", f"{att_nb:.1f} min")
    with bb_col:
        rf_b, ef_b, _   = compute_wardrop_ue(n_cars, braess=True)
        fig_b  = draw_network(rf_b,  ef_b,  braess=True,
                              title=f"WITH Braess Edge  ({n_cars} cars)")
        st.pyplot(fig_b, use_container_width=True); plt.close(fig_b)
        att_b  = avg_travel_time(rf_b, ef_b, True)
        delta  = att_b - att_nb
        st.metric("Avg Travel Time", f"{att_b:.1f} min",
                  delta=f"{delta:+.1f} min", delta_color="inverse")

    st.markdown("---")

    # ── Section B: Cooperative vs Selfish ────────────────────────────────────
    st.markdown("### 🤝 Cooperative vs Selfish Routing")
    st.markdown(
        "Selfish routing (Nash) vs system-optimal (cooperative) "
        f"at the current car count ({n_cars} cars)."
    )
    fig_cvs = draw_coop_vs_selfish(n_cars, braess_on)
    st.pyplot(fig_cvs, use_container_width=True); plt.close(fig_cvs)

    # Price of Anarchy
    rf_s, ef_s, _ = compute_wardrop_ue(n_cars, braess_on)
    rf_c, ef_c    = compute_system_optimal(n_cars, braess_on)
    cost_s = total_system_cost(rf_s, ef_s, braess_on)
    cost_c = total_system_cost(rf_c, ef_c, braess_on)
    poa    = cost_s / max(cost_c, 1e-6)
    st.metric(
        "Price of Anarchy (PoA)",
        f"{poa:.3f}",
        help="PoA = Cost(Selfish) / Cost(Optimal). Theoretical max is 4/3 ≈ 1.333.",
    )
    st.caption(
        "**Price of Anarchy** measures the cost of selfish behaviour. "
        "A PoA of 1.20 means the selfish equilibrium is 20% worse than what cooperation achieves."
    )

    st.markdown("---")

    # ── Section C: Scenario comparison table ────────────────────────────────
    st.markdown("### 📋 All-Scenario Summary")
    with st.spinner("Computing all 4 scenarios…"):
        all_results = run_all_scenarios(n_cars)

    fig_tbl = draw_scenario_table(all_results)
    st.pyplot(fig_tbl, use_container_width=True); plt.close(fig_tbl)

    df = pd.DataFrame([{
        "Scenario":          r.name,
        "Avg Travel Time":   f"{r.avg_tt:.2f} min",
        "Total System Cost": f"{r.total_cost:.0f}",
        "Nash EQ":           "YES" if r.nash else "NO",
    } for r in all_results])
    st.dataframe(df, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3  —  RL CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────
with tab_rl:
    st.subheader("🤖 Reinforcement Learning — Signal Controller")
    st.markdown("""
A **Q-learning agent** acts as a mechanism designer: it controls signal timing at the
junctions to nudge selfish drivers toward better outcomes **without changing their behaviour**.

| | |
|---|---|
| **State**   | Congestion level on edge AB (Low / Medium / High) |
| **Actions** | Favour the B-side (upper) or C-side (lower) with extra green time |
| **Reward**  | Negative of avg travel time — agent maximises this → minimises delay |
| **Algorithm** | Tabular Q-learning with ε-greedy exploration |
    """)

    if not ss.rl_on:
        st.info("Enable **RL Signal Controller** in the sidebar to train the agent.")
    else:
        n_episodes = st.slider("Training Episodes", 50, 500, 200, 50)
        if st.button("▶ Train Agent"):
            controller = SignalController(alpha=0.1, gamma=0.9, epsilon=0.3)
            bar = st.progress(0, text="Training…")
            rewards = []
            for ep in range(n_episodes):
                r = controller.run_episode(n_cars, braess_on)
                rewards.append(r)
                if ep % max(n_episodes // 20, 1) == 0:
                    bar.progress((ep+1)/n_episodes, text=f"Episode {ep+1}/{n_episodes}")
            bar.empty()

            fig_rl = draw_rl_rewards(rewards)
            st.pyplot(fig_rl, use_container_width=True); plt.close(fig_rl)

            st.markdown("**Learned Q-table**")
            q_df = pd.DataFrame(
                controller.Q,
                index=["Low (AB<33)","Med (33–66)","High (>66)"],
                columns=["Favour Upper (B-side)","Favour Lower (C-side)"],
            ).round(3)
            st.dataframe(q_df, use_container_width=True)

            avg_late = np.mean(rewards[-50:])
            st.success(
                f"Late-training avg reward: **{avg_late:.2f}**  "
                f"≈ avg travel time **{-avg_late:.1f} min**"
            )

            st.markdown("---")
            st.markdown(
                "**Game-theory connection**: The RL agent approximates the **mechanism designer** "
                "role — it changes the rules of the game (signal timings) so that self-interested "
                "drivers naturally end up at a better equilibrium. This is related to the concept "
                "of *correlated equilibria* in game theory."
            )