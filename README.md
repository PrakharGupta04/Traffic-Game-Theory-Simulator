# 🚦 Traffic Game Theory Simulator

> **B.Tech CS — Fundamentals of Game Theory Course Project**  
> An interactive simulation demonstrating Nash Equilibrium, Braess's Paradox, and Cooperative vs Selfish Routing.

---

## 📦 Project Structure

```
traffic_sim/
├── app.py              ← Streamlit dashboard (run this)
├── game_theory.py      ← All simulation & game-theory logic
├── visualisation.py    ← All Matplotlib charts & figures
├── requirements.txt    ← Python dependencies
└── README.md           ← This file
```

---

## ⚙️ Setup & Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Launch the dashboard
```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## 🗺️ The Traffic Network

```
        ┌── B ──┐
   A ───┤       ├─── D
        └── C ──┘
            ↑
       Braess Edge (B→C)
       toggleable in UI
```

| Edge | Free-flow time | Capacity | Type |
|------|---------------|----------|------|
| A→B  | 10 min        | 100 cars | Fast entry |
| B→D  | 50 min        | 100 cars | Slow exit  |
| A→C  | 50 min        | 100 cars | Slow entry |
| C→D  | 10 min        | 100 cars | Fast exit  |
| B→C  | ~0 min        | 10 cars  | **Braess edge** |

**Routes:**
- **Upper**: A→B→D (free-flow: 10+50 = 60 min)
- **Lower**: A→C→D (free-flow: 50+10 = 60 min)
- **Hybrid** *(Braess only)*: A→B→C→D

---

## 🧠 Game Theory Concepts

### 1. Nash Equilibrium (Wardrop User Equilibrium)

At equilibrium, **all used routes have equal travel time**. No single driver can reduce their commute by switching routes alone.

**Mathematical derivation** (2-route case, N cars):
- Let x cars take Route 1 (Upper), N−x take Route 2 (Lower)
- T₁(x) = 10·[1 + 0.15·(x/100)⁴]
- T₂(x) = 50·[1 + 0.15·((N−x)/100)⁴]
- Nash condition: **T₁(x*) = T₂(N−x*)**
- Solve numerically: x* ≈ N/2 for symmetric networks

### 2. Braess's Paradox

Adding the B→C edge (near-zero cost) makes every driver prefer A→B→C→D.  
This overloads A→B and C→D, raising everyone's travel time — **counterintuitive but mathematically proven**.

**Nash Equilibrium WITH Braess edge:**
- All cars take Hybrid route → travel time > 60 min
- System is *worse* than without the extra road!

### 3. Non-Cooperative vs Cooperative Games

| Property | Selfish (Nash UE) | Cooperative (System Optimal) |
|----------|-------------------|------------------------------|
| Objective | Minimise *personal* travel time | Minimise *total* system travel time |
| Mechanism | Individual best-response | Central planner / GPS authority |
| Outcome | Nash Equilibrium | System Optimal |
| Efficiency | Sub-optimal (PoA ≤ 4/3) | Optimal |

**Price of Anarchy (PoA)** = C(Nash) / C(Optimal)  
Theoretical bound for BPR networks: **PoA ≤ 4/3 ≈ 1.33**

### 4. BPR Congestion Model

```
T_e(x) = t₀ × [1 + 0.15 × (x / capacity)⁴]
```

Where:
- `t₀` = free-flow travel time
- `x` = current flow (cars)
- `capacity` = road capacity
- Parameters α=0.15, β=4 (US Bureau of Public Roads standard)

### 5. Reinforcement Learning (Signal Controller)

A **Q-learning agent** learns to set signal timings:
- **State**: Congestion level on edge AB (Low / Medium / High)
- **Actions**: Favour upper route (B-side) or lower route (C-side)
- **Reward**: −(avg travel time) — agent minimises delay
- **Algorithm**: Tabular Q-learning with ε-greedy exploration

---

## 📊 Dashboard Tabs

| Tab | Content |
|-----|---------|
| 🗺️ Live Simulation | Network graph, KPI cards, Nash EQ badge, route/edge metrics |
| ⚡ Braess's Paradox | Side-by-side comparison, Braess penalty chart |
| 🤝 Coop vs Selfish | Bar charts, Price of Anarchy metric |
| 📈 Sensitivity | Travel time vs car count curves |
| 🤖 RL Controller | Q-learning training, Q-table display |
| 📚 Concepts & Viva | Theory cards, viva Q&A, demo script |

---

## 🎤 Viva Quick-Reference

**Q: What is Nash Equilibrium in routing?**  
A: A state where all used routes have equal travel time, and no driver can reduce their commute by switching routes.

**Q: Why doesn't Nash minimise total travel time?**  
A: Drivers ignore the externality they impose on others. Cooperative routing internalises this.

**Q: Explain Braess's Paradox.**  
A: Adding a shortcut tempts all selfish drivers to use it, overloading the feeder roads and worsening everyone's travel time.

**Q: What is Price of Anarchy?**  
A: Ratio of system cost under selfish routing to system cost under cooperative routing. Bounded by 4/3 for BPR networks.

---

## 📚 References

1. Wardrop, J.G. (1952). Some theoretical aspects of road traffic research. *ICE Proceedings*.
2. Braess, D. (1968). Über ein Paradoxon aus der Verkehrsplanung. *Unternehmensforschung*.
3. Roughgarden, T. & Tardos, É. (2002). How bad is selfish routing? *J. ACM*.
4. Bureau of Public Roads (1964). *Traffic Assignment Manual*.
5. Sutton, R.S. & Barto, A.G. (2018). *Reinforcement Learning: An Introduction*.
