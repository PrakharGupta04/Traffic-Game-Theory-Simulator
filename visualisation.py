"""
visualisation.py  v2
====================
All Matplotlib figures for the Streamlit dashboard.

New in v2:
  draw_animated_network  — car dots sliding along edges; focus-car highlight
  draw_live_tt_chart     — rolling avg-travel-time trace updated each demo step
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict, List, Optional

from game_theory import (
    NODE_POSITIONS, EDGES_BASE, EDGE_BRAESS,
    ROUTES_BASE, ROUTES_BRAESS, ROUTE_COLORS,
    travel_time, route_travel_time,
    ScenarioResult,
)

# ── Palette ─────────────────────────────────────────────────────────────────
BG      = "#0f1117"
SURFACE = "#1a1f2e"
ACCENT  = "#6366f1"
TEXT    = "#e2e8f0"
GREEN   = "#22c55e"
YELLOW  = "#eab308"
RED     = "#ef4444"
BLUE    = "#3b82f6"
AMBER   = "#f59e0b"
FOCUS   = "#f0abfc"          # bright magenta for "your car"

CONG_COLORS = {"green": GREEN, "orange": YELLOW, "red": RED}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": SURFACE,
    "axes.edgecolor": "#334155", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
    "grid.color": "#1e293b", "grid.linestyle": "--",
    "font.family": "DejaVu Sans", "font.size": 11,
})


# ── Helpers ──────────────────────────────────────────────────────────────────

def _cong_color(flow: float, cap: float) -> str:
    if cap < 1.0:
        return GREEN if flow < 30 else (YELLOW if flow < 70 else RED)
    r = flow / max(cap, 1e-6)
    return GREEN if r < 0.4 else (YELLOW if r < 0.7 else RED)


def _lw(flow: float) -> float:
    return 1.5 + 8.5 * min(flow / 100.0, 1.0)


def _lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _draw_road_layer(ax, edges, edge_flows, braess):
    """Shared road-drawing used by both static and animated figures."""
    for eid, edata in edges.items():
        pf = NODE_POSITIONS[edata["from"]]
        pt = NODE_POSITIONS[edata["to"]]
        flow  = edge_flows.get(eid, 0.0)
        color = _cong_color(flow, edata["cap"])
        rad   = "arc3,rad=0.0" if eid != "BC" else "arc3,rad=0.18"
        ax.annotate("", xy=pt, xytext=pf,
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    lw=_lw(flow), mutation_scale=16,
                                    connectionstyle=rad), zorder=1)
    for node, pos in NODE_POSITIONS.items():
        ax.add_patch(plt.Circle(pos, 0.057, color=ACCENT, zorder=7))
        ax.text(pos[0], pos[1], node, ha="center", va="center",
                fontsize=14, color="white", weight="bold", zorder=8)


# ---------------------------------------------------------------------------
# 1. Static network
# ---------------------------------------------------------------------------

def draw_network(route_flows: Dict[str, float],
                 edge_flows:  Dict[str, float],
                 braess: bool = False,
                 title: str = "") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.08, 1.08); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13, color=TEXT, pad=8, weight="bold")

    edges = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    _draw_road_layer(ax, edges, edge_flows, braess)

    # Edge labels
    for eid, edata in edges.items():
        pf  = NODE_POSITIONS[edata["from"]]
        pt  = NODE_POSITIONS[edata["to"]]
        flow = edge_flows.get(eid, 0.0)
        mx, my = (pf[0]+pt[0])/2, (pf[1]+pt[1])/2
        if eid == "BC": mx += 0.05; my += 0.09
        tt_v = travel_time(flow, edata)
        ax.text(mx, my, f"{int(flow)} cars\n{tt_v:.1f} min",
                ha="center", va="center", fontsize=8, color=TEXT, weight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc=SURFACE,
                          ec=_cong_color(flow, edata["cap"]), lw=1, alpha=0.9), zorder=4)

    handles = [mpatches.Patch(color=c, label=l) for c, l in
               [(GREEN,"Low"),(YELLOW,"Moderate"),(RED,"High")]]
    ax.legend(handles=handles, loc="lower center", ncol=3,
              frameon=True, facecolor=SURFACE, edgecolor=ACCENT,
              fontsize=8, labelcolor=TEXT)
    fig.tight_layout(); return fig


# ---------------------------------------------------------------------------
# 2. Animated network  (NEW)
# ---------------------------------------------------------------------------

def draw_animated_network(route_flows: Dict[str, float],
                           edge_flows:  Dict[str, float],
                           tick: int,
                           braess: bool = False,
                           title: str = "") -> plt.Figure:
    """
    Render car dots sliding along edges.

    tick   : frame index (0-99), caller increments each refresh.
    Speed  : inversely proportional to route travel time — congested routes
             show visibly slower dots.
    Focus car (bright magenta): shown on the busiest route to represent the
             user, demonstrating how selfish choices affect individual outcome.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.set_xlim(-0.08, 1.12); ax.set_ylim(-0.10, 1.10)
    ax.axis("off"); ax.set_facecolor(BG); fig.patch.set_facecolor(BG)
    if title:
        ax.set_title(title, fontsize=12, color=TEXT, pad=6, weight="bold")

    edges  = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    routes = ROUTES_BRAESS if braess else ROUTES_BASE

    _draw_road_layer(ax, edges, edge_flows, braess)

    # Edge travel-time labels (compact)
    for eid, edata in edges.items():
        pf = NODE_POSITIONS[edata["from"]]
        pt = NODE_POSITIONS[edata["to"]]
        flow = edge_flows.get(eid, 0.0)
        mx, my = (pf[0]+pt[0])/2, (pf[1]+pt[1])/2
        if eid == "BC": mx += 0.05; my += 0.10
        tt_v = travel_time(flow, edata)
        ax.text(mx, my, f"{tt_v:.0f}m",
                ha="center", va="center", fontsize=7,
                color=_cong_color(flow, edata["cap"]), weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc=BG,
                          ec=_cong_color(flow, edata["cap"]), lw=0.7, alpha=0.85), zorder=3)

    # Focus route = busiest (most cars)
    focus_route = max(route_flows, key=lambda r: route_flows[r]) if route_flows else None

    for route_name, route_edges_list in routes.items():
        flow = route_flows.get(route_name, 0.0)
        if flow < 0.5:
            continue

        is_focus = (route_name == focus_route)

        # Build ordered segment list: [(pos_from, pos_to, eid), ...]
        segs = [(NODE_POSITIONS[edges[e]["from"]],
                 NODE_POSITIONS[edges[e]["to"]], e)
                for e in route_edges_list]

        seg_tt   = [travel_time(edge_flows.get(e, 0), edges[e]) for _, _, e in segs]
        total_tt = max(sum(seg_tt), 1e-6)
        seg_frac = [t / total_tt for t in seg_tt]

        # Dots per route proportional to flow; speed inversely proportional to tt
        n_dots = max(int(flow / 7), 2)
        # Normalize speed: fewer ticks to complete journey when travel time is low
        # base: 60-min journey takes ~60 ticks.  Scale so display looks smooth.
        ticks_per_lap = max(total_tt * 1.8, 30)
        speed_frac    = 1.0 / ticks_per_lap   # fraction of journey per tick

        for i in range(n_dots):
            phase    = i / n_dots
            progress = (tick * speed_frac + phase) % 1.0

            # Map progress to a position on the route
            cumfrac  = 0.0
            dot_pos  = segs[-1][1]   # fallback: destination
            for (pf, pt, _), sf in zip(segs, seg_frac):
                if progress <= cumfrac + sf:
                    local_t = (progress - cumfrac) / max(sf, 1e-9)
                    dot_pos = _lerp(pf, pt, min(max(local_t, 0.0), 1.0))
                    break
                cumfrac += sf

            if is_focus and i == 0:
                ax.scatter(*dot_pos, s=70, color=FOCUS, zorder=6,
                           edgecolors="white", linewidths=1.2)
                
                ax.text(dot_pos[0], dot_pos[1]+0.08, "YOU",
                        ha="center", va="center", fontsize=7,
                        color=FOCUS, weight="bold", zorder=7)
            else:
                dot_color = ROUTE_COLORS.get(route_name, BLUE)
                ax.scatter(*dot_pos, s=36, color=dot_color,
                           alpha=0.85, zorder=4, linewidths=0)

    # Legend
    legend_handles = [
        mpatches.Patch(color=GREEN,  label="Low congestion"),
        mpatches.Patch(color=YELLOW, label="Moderate"),
        mpatches.Patch(color=RED,    label="High congestion"),
        plt.Line2D([0],[0], marker="o", color=BG, markerfacecolor=FOCUS,
                   markersize=8, label="Your car"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", ncol=4,
              frameon=True, facecolor=SURFACE, edgecolor=ACCENT,
              fontsize=7.5, labelcolor=TEXT)
    fig.tight_layout(pad=0.3); return fig


# ---------------------------------------------------------------------------
# 3. Live travel-time chart  (NEW)
# ---------------------------------------------------------------------------

def draw_live_tt_chart(history: List[dict]) -> plt.Figure:
    """
    history: list of dicts {step_label, avg_tt, mode, braess}

    Plots a step-by-step trace of avg travel time coloured by routing mode.
    Braess-active steps get a subtle red background band.
    """
    if not history:
        fig, ax = plt.subplots(figsize=(8, 2.6))
        ax.set_title("Avg Travel Time — start the guided demo to see live data",
                     color=TEXT, fontsize=10)
        ax.axis("off"); return fig

    steps   = list(range(len(history)))
    tt_vals = [h["avg_tt"]         for h in history]
    modes   = [h.get("mode","selfish") for h in history]
    labels  = [h.get("step_label","") for h in history]

    fig, ax = plt.subplots(figsize=(8, 2.8))

    # Braess background bands
    for i, h in enumerate(history):
        if h.get("braess"):
            ax.axvspan(i-0.45, i+0.45, alpha=0.09, color=RED, zorder=0)

    # Line segments coloured by mode
    for i in range(1, len(steps)):
        c = RED if modes[i] == "selfish" else GREEN
        ax.plot([steps[i-1], steps[i]], [tt_vals[i-1], tt_vals[i]],
                color=c, lw=2.4, solid_capstyle="round", zorder=2)

    # Dots
    for s, tt, m in zip(steps, tt_vals, modes):
        ax.scatter(s, tt, color=(RED if m=="selfish" else GREEN),
                   s=58, zorder=4, linewidths=1, edgecolors="white")

    # Current value annotation
    ax.axhline(tt_vals[-1], color=AMBER, lw=1.1, linestyle="--", alpha=0.55)
    ax.text(steps[-1]+0.12, tt_vals[-1], f" {tt_vals[-1]:.1f} min",
            va="center", fontsize=9, color=AMBER, weight="bold")

    ax.set_xticks(steps)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Avg Travel Time (min)", fontsize=9)
    ax.set_title("System Travel Time — Live Trace", fontsize=10,
                 color=TEXT, weight="bold")
    ax.set_xlim(-0.6, max(steps)+0.9)
    ax.grid(axis="y", alpha=0.3)

    ax.plot([],[],color=RED,  lw=2.4,label="Selfish")
    ax.plot([],[],color=GREEN,lw=2.4,label="Cooperative")
    ax.legend(facecolor=SURFACE, edgecolor=ACCENT, labelcolor=TEXT,
              fontsize=8, loc="upper right")
    fig.tight_layout(pad=0.4); return fig


# ---------------------------------------------------------------------------
# 4–9.  Existing chart functions  (kept identical to v1)
# ---------------------------------------------------------------------------

def draw_route_distribution(route_flows, n_cars, title="Route Distribution"):
    fig, ax = plt.subplots(figsize=(7, 3.0))
    names  = list(route_flows.keys())
    values = [route_flows[r] for r in names]
    colors = [ROUTE_COLORS.get(r, ACCENT) for r in names]
    bars = ax.barh(names, values, color=colors, height=0.5, edgecolor=BG, lw=1.5)
    for bar, val in zip(bars, values):
        pct = 100*val/max(n_cars,1)
        ax.text(val+0.5, bar.get_y()+bar.get_height()/2,
                f"{val:.0f} cars ({pct:.1f}%)", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Number of Cars"); ax.set_title(title, fontsize=11, color=TEXT, weight="bold")
    ax.set_xlim(0, n_cars*1.3); ax.grid(axis="x", alpha=0.4)
    fig.tight_layout(); return fig


def draw_braess_comparison(n_cars_range=None):
    from game_theory import compute_wardrop_ue, avg_travel_time
    if n_cars_range is None:
        n_cars_range = list(range(10, 101, 5))
    tt_no, tt_b = [], []
    for n in n_cars_range:
        rf1,ef1,_ = compute_wardrop_ue(n, False); tt_no.append(avg_travel_time(rf1,ef1,False))
        rf2,ef2,_ = compute_wardrop_ue(n, True);  tt_b.append(avg_travel_time(rf2,ef2,True))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(n_cars_range, tt_no, color=GREEN, lw=2.5, label="Without Braess Edge", marker="o", ms=4)
    ax.plot(n_cars_range, tt_b,  color=RED,   lw=2.5, label="With Braess Edge",    marker="s", ms=4)
    ax.fill_between(n_cars_range, tt_no, tt_b,
                    where=[b>a for a,b in zip(tt_no,tt_b)],
                    alpha=0.18, color=RED, label="Braess penalty zone")
    ax.set_xlabel("Number of Cars"); ax.set_ylabel("Avg Travel Time (min)")
    ax.set_title("Braess's Paradox — Adding a Road Makes Things Worse",
                 fontsize=11, color=TEXT, weight="bold")
    ax.legend(facecolor=SURFACE, edgecolor=ACCENT, labelcolor=TEXT)
    ax.grid(alpha=0.4); fig.tight_layout(); return fig


def draw_coop_vs_selfish(n_cars, braess=False):
    from game_theory import (compute_wardrop_ue, compute_system_optimal,
                              avg_travel_time, total_system_cost)
    rf_s,ef_s,_ = compute_wardrop_ue(n_cars, braess)
    rf_c,ef_c   = compute_system_optimal(n_cars, braess)
    avg_s = avg_travel_time(rf_s,ef_s,braess); avg_c = avg_travel_time(rf_c,ef_c,braess)
    cost_s= total_system_cost(rf_s,ef_s,braess); cost_c=total_system_cost(rf_c,ef_c,braess)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax,(vals,label) in zip(axes,[([avg_s,avg_c],"Avg Travel Time (min)"),
                                      ([cost_s,cost_c],"Total System Cost (car·min)")]):
        bars = ax.bar(["Selfish\n(Nash)","Cooperative\n(System Opt)"],
                      vals, color=[RED,GREEN], width=0.45, edgecolor=BG, lw=2)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=11, color=TEXT, weight="bold")
        ax.set_ylabel(label); ax.set_title(label, fontsize=10, color=TEXT, weight="bold")
        ax.grid(axis="y",alpha=0.4); ax.set_ylim(0, max(vals)*1.28)
    improvement=100*(avg_s-avg_c)/max(avg_s,1e-6)
    fig.suptitle(f"Cooperative routing saves {improvement:.1f}% in avg travel time",
                 fontsize=11, color=AMBER, weight="bold")
    fig.tight_layout(); return fig


def draw_scenario_table(results):
    fig, ax = plt.subplots(figsize=(10, len(results)*0.65+1.1))
    ax.axis("off")
    tbl = ax.table(
        cellText=[[r.name, f"{r.avg_tt:.2f} min", f"{r.total_cost:.0f}",
                   "YES" if r.nash else "NO"] for r in results],
        colLabels=["Scenario","Avg Travel Time","Total Cost","Nash EQ"],
        cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1,1.8)
    for (row,col),cell in tbl.get_celld().items():
        cell.set_facecolor(SURFACE if row>0 else "#1e3a5f")
        cell.set_edgecolor("#334155")
        cell.set_text_props(color=TEXT, weight="bold" if row==0 else "normal")
    ax.set_title("Scenario Comparison Summary", fontsize=12, color=TEXT,
                 weight="bold", pad=10)
    fig.tight_layout(); return fig


def draw_rl_rewards(rewards):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    smoothed = np.convolve(rewards, np.ones(10)/10, mode="valid")
    ax.plot(rewards, color=ACCENT, alpha=0.3, lw=1, label="Raw reward")
    ax.plot(range(9,len(rewards)), smoothed, color=AMBER, lw=2, label="Smoothed (10-ep avg)")
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (−avg travel time)")
    ax.set_title("RL Signal Controller Learning Curve", fontsize=11, color=TEXT, weight="bold")
    ax.legend(facecolor=SURFACE, edgecolor=ACCENT, labelcolor=TEXT)
    ax.grid(alpha=0.4); fig.tight_layout(); return fig


def draw_tt_vs_cars(braess=False, mode="selfish"):
    from game_theory import compute_wardrop_ue, compute_system_optimal, avg_travel_time
    car_range = range(10,101,5)
    tt_values = []
    for n in car_range:
        if mode=="selfish": rf,ef,_ = compute_wardrop_ue(n,braess)
        else:               rf,ef   = compute_system_optimal(n,braess)
        tt_values.append(avg_travel_time(rf,ef,braess))
    fig, ax = plt.subplots(figsize=(7,3.5))
    color = BLUE if mode=="selfish" else GREEN
    ax.plot(list(car_range),tt_values,color=color,lw=2.5,marker="o",ms=4,label=f"{mode.title()} routing")
    ax.fill_between(list(car_range),tt_values,alpha=0.15,color=color)
    ax.set_xlabel("Number of Cars"); ax.set_ylabel("Avg Travel Time (min)")
    ax.set_title(f"Travel Time vs Volume — {'With' if braess else 'Without'} Braess Edge",
                 fontsize=11, color=TEXT, weight="bold")
    ax.legend(facecolor=SURFACE, edgecolor=ACCENT, labelcolor=TEXT)
    ax.grid(alpha=0.4); fig.tight_layout(); return fig
    
    
    import plotly.graph_objects as go
import numpy as np

import plotly.graph_objects as go
import numpy as np

import plotly.graph_objects as go

def draw_plotly_network_animation(edge_flows, route_flows, steps=35, braess=False):

    pos = {
        "A": (0, 0),
        "B": (1, 1),
        "C": (1, -1),
        "D": (2, 0),
    }

    edges = [
        ("A", "B"),
        ("B", "D"),
        ("A", "C"),
        ("C", "D"),
    ]
    if braess:
        edges.append(("B", "C"))

    def edge_color(flow):
        if flow < 20:
            return "#22c55e"
        elif flow < 60:
            return "#eab308"
        else:
            return "#ef4444"

    def edge_speed(flow):
        return max(0.3, 1.2 - flow/100)

    frames = []

    busiest_edge = max(edge_flows, key=edge_flows.get) if edge_flows else "AB"

    for t in range(steps):
        data = []

        for u, v in edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]

            flow = edge_flows.get(f"{u}{v}", 0)
            color = edge_color(flow)
            speed = edge_speed(flow)

            # road
            data.append(go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=8, color=color),
                hoverinfo="none"
            ))

            # cars
            num_dots = max(int(flow / 6), 2)

            for i in range(num_dots):
                progress = ((t * speed) / steps + i / num_dots) % 1

                x = x0 + (x1 - x0) * progress
                y = y0 + (y1 - y0) * progress

                data.append(go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers",
                    marker=dict(size=7, color=color, opacity=0.8),
                    showlegend=False
                ))

        # YOU car (on busiest edge)
        u, v = busiest_edge[0], busiest_edge[1]
        x0, y0 = pos[u]
        x1, y1 = pos[v]

        flow = edge_flows.get(busiest_edge, 0)
        speed = edge_speed(flow)

        progress = ((t * speed) / steps) % 1

        x = x0 + (x1 - x0) * progress
        y = y0 + (y1 - y0) * progress

        data.append(go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            text=["YOU"],
            textposition="top center",
            marker=dict(
                size=14,
                color="#f0abfc",
                line=dict(width=2, color="white")
            ),
            showlegend=False
        ))

        frames.append(go.Frame(data=data))

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
        plot_bgcolor="#0f1117",
        paper_bgcolor="#0f1117",
        updatemenus=[{
            "type": "buttons",
            "buttons": [
                {
                    "label": "▶ Play",
                    "method": "animate",
                    "args": [None, {"frame": {"duration": 120, "redraw": True}}]
                }
            ]
        }]
    )

    return fig