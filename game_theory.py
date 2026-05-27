"""
game_theory.py
==============
Core game-theory and traffic-simulation logic.

Concepts implemented
---------------------
1. Congestion-dependent travel time  : T(x) = t_free + α * (x / capacity)^β
2. Nash Equilibrium detection        : No driver can unilaterally reduce their travel time.
3. Braess's Paradox                  : Adding a zero-cost shortcut worsens overall travel.
4. Non-Cooperative vs Cooperative    : Selfish (Wardrop UE) vs System-Optimal routing.
5. Reinforcement Learning (optional) : Q-learning signal controller minimising avg wait.
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# Network definition
# ---------------------------------------------------------------------------

NODES = ["A", "B", "C", "D"]

# Each route is a list of edge keys that a car must traverse.
# Base network (no Braess edge):
#   Route 1 (Upper): A→B → B→D      free-flow time: 10 + 50 = 60 min
#   Route 2 (Lower): A→C → C→D      free-flow time: 50 + 10 = 60 min
#
# With Braess edge B→C (zero free-flow cost, near-zero capacity):
#   Route 3 (Hybrid): A→B → B→C → C→D

EDGES_BASE = {
    # Classic Braess network (near-linear travel time):
    # T_AB ≈ x  (t0≈0, grows linearly with flow — congestion-sensitive)
    # T_BD = 45  (constant — unaffected by load)
    # T_AC = 45  (constant — unaffected by load)
    # T_CD ≈ x  (mirrors AB)
    #
    # Nash EQ without BC (N=100): 50 cars each route, T = 50+45 = 95 min
    "AB": {"from": "A", "to": "B", "t0": 0.001, "cap": 0.001, "alpha": 1.0, "beta": 1.0},
    "BD": {"from": "B", "to": "D", "t0": 45.0,  "cap": 1.0,   "alpha": 0.0, "beta": 1.0},
    "AC": {"from": "A", "to": "C", "t0": 45.0,  "cap": 1.0,   "alpha": 0.0, "beta": 1.0},
    "CD": {"from": "C", "to": "D", "t0": 0.001, "cap": 0.001, "alpha": 1.0, "beta": 1.0},
}

EDGE_BRAESS = {
    # B→C shortcut: constant 0 min (zero-cost, capacity-insensitive)
    # With BC=0, Nash EQ shifts: Braess paradox gives T ≈ 100 min (+5 min vs without)
    # Dominant strategy trap: everyone uses A→B→C→D, overloading AB and CD
    "BC": {"from": "B", "to": "C", "t0": 0.001, "cap": 1.0, "alpha": 0.0, "beta": 1.0},
}

ROUTES_BASE = {
    "Upper (A→B→D)": ["AB", "BD"],
    "Lower (A→C→D)": ["AC", "CD"],
}

ROUTES_BRAESS = {
    "Upper (A→B→D)":     ["AB", "BD"],
    "Lower (A→C→D)":     ["AC", "CD"],
    "Hybrid (A→B→C→D)":  ["AB", "BC", "CD"],
}

NODE_POSITIONS = {
    "A": (0.0, 0.5),
    "B": (0.45, 0.85),
    "C": (0.45, 0.15),
    "D": (0.90, 0.5),
}

ROUTE_COLORS = {
    "Upper (A→B→D)":    "#3b82f6",   # blue
    "Lower (A→C→D)":    "#10b981",   # green
    "Hybrid (A→B→C→D)": "#f59e0b",   # amber
}


# ---------------------------------------------------------------------------
# Travel-time model  (BPR function — Bureau of Public Roads)
# ---------------------------------------------------------------------------

def travel_time(flow: float, edge: dict) -> float:
    """
    BPR (Bureau of Public Roads) travel-time function:
        T(x) = t0 * [1 + α * (x / capacity)^β]
    where x = flow (number of cars on the edge).
    """
    t0, cap, alpha, beta = edge["t0"], edge["cap"], edge["alpha"], edge["beta"]
    return t0 * (1.0 + alpha * (flow / cap) ** beta)


def route_travel_time(flows_on_edges: Dict[str, float],
                      route_edges: List[str],
                      edges: dict) -> float:
    """Sum of edge travel-times along a route."""
    return sum(travel_time(flows_on_edges.get(e, 0.0), edges[e]) for e in route_edges)


# ---------------------------------------------------------------------------
# Wardrop User Equilibrium (Nash Equilibrium for routing)
# ---------------------------------------------------------------------------

def compute_wardrop_ue(n_cars: int,
                       braess: bool = False,
                       n_iter: int = 2000,
                       lr: float = 0.05) -> Tuple[Dict[str, float], Dict[str, float], bool]:
    """
    Find the Wardrop User Equilibrium (= Nash Equilibrium for routing)
    using the Method of Successive Averages (MSA).

    At UE: all used routes have equal travel time; unused routes have ≥ that time.

    Returns
    -------
    route_flows  : cars on each route
    edge_flows   : cars on each edge
    nash_reached : True if equilibrium conditions are satisfied
    """
    routes = ROUTES_BRAESS if braess else ROUTES_BASE
    edges  = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    route_names = list(routes.keys())
    n_routes = len(route_names)

    # Initialise flows uniformly
    route_flows = {r: n_cars / n_routes for r in route_names}

    for iteration in range(1, n_iter + 1):
        # Step 1: compute edge flows from route flows
        edge_flows = _edge_flows_from_routes(route_flows, routes)

        # Step 2: compute travel time for each route
        tt = {r: route_travel_time(edge_flows, routes[r], edges) for r in route_names}

        # Step 3: all-or-nothing assignment to best route
        best = min(tt, key=tt.get)
        aon = {r: (n_cars if r == best else 0.0) for r in route_names}

        # Step 4: MSA update
        step = 1.0 / iteration
        for r in route_names:
            route_flows[r] = (1 - step) * route_flows[r] + step * aon[r]

    edge_flows = _edge_flows_from_routes(route_flows, routes)
    tt = {r: route_travel_time(edge_flows, routes[r], edges) for r in route_names}

    # Nash check: used routes (flow > 0.5) must all have approx equal travel time
    used_times = [tt[r] for r in route_names if route_flows[r] > 0.5]
    nash_reached = (len(used_times) == 0 or
                    (max(used_times) - min(used_times)) < 0.5)

    return route_flows, edge_flows, nash_reached


# ---------------------------------------------------------------------------
# System-Optimal (Cooperative) routing
# ---------------------------------------------------------------------------

def compute_system_optimal(n_cars: int,
                            braess: bool = False,
                            n_iter: int = 2000) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    System-Optimal (SO) assignment minimises TOTAL travel time = Σ x_e * T_e(x_e).
    Uses Frank-Wolfe (linearised sub-problem is all-or-nothing on marginal costs).

    At SO: social planner routes cars to minimise total delay — cooperative outcome.
    """
    routes = ROUTES_BRAESS if braess else ROUTES_BASE
    edges  = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    route_names = list(routes.keys())
    n_routes = len(route_names)

    route_flows = {r: n_cars / n_routes for r in route_names}

    for iteration in range(1, n_iter + 1):
        edge_flows = _edge_flows_from_routes(route_flows, routes)

        # Marginal cost = T(x) + x * T'(x)
        marginal = {e: _marginal_cost(edge_flows.get(e, 0.0), edges[e]) for e in edges}

        # AON on marginal costs
        mc_route = {r: sum(marginal[e] for e in routes[r]) for r in route_names}
        best = min(mc_route, key=mc_route.get)
        aon = {r: (n_cars if r == best else 0.0) for r in route_names}

        step = 1.0 / iteration
        for r in route_names:
            route_flows[r] = (1 - step) * route_flows[r] + step * aon[r]

    edge_flows = _edge_flows_from_routes(route_flows, routes)
    return route_flows, edge_flows


def _marginal_cost(flow: float, edge: dict) -> float:
    """Marginal social cost: T(x) + x * dT/dx."""
    t0, cap, alpha, beta = edge["t0"], edge["cap"], edge["alpha"], edge["beta"]
    T   = t0 * (1.0 + alpha * (flow / cap) ** beta)
    dT  = t0 * alpha * beta * (flow ** (beta - 1)) / (cap ** beta)
    return T + flow * dT


def _edge_flows_from_routes(route_flows: Dict[str, float],
                             routes: Dict[str, List[str]]) -> Dict[str, float]:
    """Aggregate car counts onto edges from route-level flows."""
    ef: Dict[str, float] = {}
    for rname, fedges in routes.items():
        for e in fedges:
            ef[e] = ef.get(e, 0.0) + route_flows[rname]
    return ef


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def avg_travel_time(route_flows: Dict[str, float],
                    edge_flows: Dict[str, float],
                    braess: bool = False) -> float:
    """Weighted average travel time across all cars."""
    routes = ROUTES_BRAESS if braess else ROUTES_BASE
    edges  = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    total_cars = sum(route_flows.values())
    if total_cars < 1e-6:
        return 0.0
    total_time = sum(
        route_flows[r] * route_travel_time(edge_flows, routes[r], edges)
        for r in routes
    )
    return total_time / total_cars


def total_system_cost(route_flows: Dict[str, float],
                      edge_flows: Dict[str, float],
                      braess: bool = False) -> float:
    """Sum of all individual travel times = system-level cost."""
    routes = ROUTES_BRAESS if braess else ROUTES_BASE
    edges  = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
    return sum(
        route_flows[r] * route_travel_time(edge_flows, routes[r], edges)
        for r in routes
    )


def congestion_level(flow: float, capacity: float) -> str:
    """Return a colour label based on v/c ratio."""
    ratio = flow / max(capacity, 1)
    if ratio < 0.4:   return "green"
    elif ratio < 0.7: return "orange"
    else:             return "red"


# ---------------------------------------------------------------------------
# Scenario comparison (for comparison table & graphs)
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    name: str
    n_cars: int
    braess: bool
    mode: str            # "selfish" | "cooperative"
    route_flows: Dict[str, float]
    edge_flows: Dict[str, float]
    nash: bool = False

    @property
    def avg_tt(self) -> float:
        return avg_travel_time(self.route_flows, self.edge_flows, self.braess)

    @property
    def total_cost(self) -> float:
        return total_system_cost(self.route_flows, self.edge_flows, self.braess)

    @property
    def route_travel_times(self) -> Dict[str, float]:
        routes = ROUTES_BRAESS if self.braess else ROUTES_BASE
        edges  = {**EDGES_BASE, **(EDGE_BRAESS if self.braess else {})}
        return {r: route_travel_time(self.edge_flows, routes[r], edges) for r in routes}


def run_all_scenarios(n_cars: int) -> List[ScenarioResult]:
    """Run all four main scenarios and return results for comparison."""
    results = []

    for braess in [False, True]:
        tag = "w/ Braess Edge" if braess else "No Braess Edge"

        # Selfish (UE / Nash)
        rf, ef, nash = compute_wardrop_ue(n_cars, braess)
        results.append(ScenarioResult(
            name=f"Selfish, {tag}", n_cars=n_cars, braess=braess,
            mode="selfish", route_flows=rf, edge_flows=ef, nash=nash
        ))

        # Cooperative (SO)
        rf2, ef2 = compute_system_optimal(n_cars, braess)
        results.append(ScenarioResult(
            name=f"Cooperative, {tag}", n_cars=n_cars, braess=braess,
            mode="cooperative", route_flows=rf2, edge_flows=ef2, nash=False
        ))

    return results


# ---------------------------------------------------------------------------
# Simple Q-Learning traffic signal controller (optional RL component)
# ---------------------------------------------------------------------------

class SignalController:
    """
    Tabular Q-learning controller that decides which direction gets green
    at junction B/C to minimise waiting cars.

    State  : discretised load on AB edge (0-low, 1-med, 2-high)
    Actions: 0 = favour B-side (AB gets green),  1 = favour C-side (AC gets green)
    Reward : -1 * (total cars waiting)
    """

    def __init__(self, alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 0.2):
        self.alpha   = alpha
        self.gamma   = gamma
        self.epsilon = epsilon
        self.Q       = np.zeros((3, 2))   # states × actions
        self.episode_rewards: List[float] = []

    def _state(self, ab_flow: float) -> int:
        if ab_flow < 33:   return 0
        elif ab_flow < 67: return 1
        else:              return 2

    def act(self, ab_flow: float) -> int:
        s = self._state(ab_flow)
        if random.random() < self.epsilon:
            return random.randint(0, 1)
        return int(np.argmax(self.Q[s]))

    def update(self, ab_flow: float, action: int,
               reward: float, next_ab_flow: float):
        s  = self._state(ab_flow)
        s2 = self._state(next_ab_flow)
        td = reward + self.gamma * np.max(self.Q[s2]) - self.Q[s, action]
        self.Q[s, action] += self.alpha * td
        self.episode_rewards.append(reward)

    def run_episode(self, n_cars: int, braess: bool = False) -> float:
        """
        Simulate one episode: controller picks action, we apply a small
        capacity boost to the favoured route, compute new flows & reward.
        """
        rf, ef, _ = compute_wardrop_ue(n_cars, braess)
        ab_flow   = ef.get("AB", 0.0)
        action    = self.act(ab_flow)

        # Simulate effect: boost capacity of chosen side by 20 %
        edges_mod = {**EDGES_BASE, **(EDGE_BRAESS if braess else {})}
        if action == 0:
            edges_mod["AB"] = {**edges_mod["AB"], "cap": edges_mod["AB"]["cap"] * 1.2}
        else:
            edges_mod["AC"] = {**edges_mod["AC"], "cap": edges_mod["AC"]["cap"] * 1.2}

        # Re-run UE with modified capacities (quick 500-iter)
        routes = ROUTES_BRAESS if braess else ROUTES_BASE
        rn = list(routes.keys())
        rf2 = {r: n_cars / len(rn) for r in rn}
        for it in range(1, 501):
            ef2 = _edge_flows_from_routes(rf2, routes)
            tt2 = {r: sum(travel_time(ef2.get(e, 0), edges_mod[e]) for e in routes[r]) for r in rn}
            best = min(tt2, key=tt2.get)
            aon  = {r: (n_cars if r == best else 0.0) for r in rn}
            step = 1.0 / it
            for r in rn:
                rf2[r] = (1 - step) * rf2[r] + step * aon[r]

        ef2 = _edge_flows_from_routes(rf2, routes)
        total_tt = sum(rf2[r] * sum(travel_time(ef2.get(e, 0), edges_mod[e])
                                    for e in routes[r]) for r in rn)
        reward = -total_tt / max(n_cars, 1)

        next_ab = ef2.get("AB", 0.0)
        self.update(ab_flow, action, reward, next_ab)
        return reward
