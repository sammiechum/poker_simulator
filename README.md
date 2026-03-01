# Poker Simulator: CRM and Bayesian Strategies

A terminal-based Texas Hold'em poker game where you play against three algorithms, each powered by a different decision-making algorithm from game theory and Bayesian statistics.

The first is counterfactual regret minimization, known to be  a strong Poker strategy. 
The other two are based off Bayesian statistics: best response and max a posteriori response. 

---

## Quickstart

```bash
cd bayesian_crm_algorithm
python main.py
```

No external dependencies — pure Python standard library.

---

## Project Structure

```
bayesian_crm_algorithm/
├── main.py           # Terminal UI, game loop, human input
├── game.py           # PlayerState, GameState, betting-round engine
├── ai_players.py     # Three AI agents (CFR, BBR, MAP)
└── poker_engine.py   # Cards, Deck, hand evaluation, Monte Carlo estimator
```

---

## Game Rules

| Setting | Value |
|---|---|
| Players | 1 human + 3 AI opponents |
| Starting chips | 500 each |
| Small blind | 10 |
| Big blind | 25 |
| Format | No-limit Texas Hold'em |
| Streets | Pre-flop → Flop → Turn → River → Showdown |

### Hand Rankings (strongest to weakest)

1. Royal Flush
2. Straight Flush
3. Four of a Kind
4. Full House
5. Flush
6. Straight
7. Three of a Kind
8. Two Pair
9. One Pair
10. High Card

### Betting Actions

- **Check** — pass the action (only when no bet is owed)
- **Call** — match the current bet
- **Raise** — increase the bet; all other active players must respond
- **Fold** — discard your hand and forfeit the current pot

---

## The AI Agents

### CFR-Bot — Counterfactual Regret Minimization

**What it is:** A game-theoretic algorithm that iteratively minimises regret over repeated decisions, converging toward a Nash equilibrium mixed strategy.

**How it works:**

1. The agent's information state is encoded as `(street, hand_bucket, bet_pressure)`, where hand bucket is one of six strength tiers derived from a Monte Carlo win-rate estimate and bet pressure is `none / small / large`.
2. For each information state, the agent maintains a **cumulative regret** table over actions `{fold, check, call, raise}`.
3. Action selection uses **regret matching**: each action is chosen with probability proportional to its positive cumulative regret. If all regrets are non-positive, the agent plays uniformly at random.
4. After every decision, counterfactual utilities are estimated for all actions and the chosen action's utility is subtracted, producing per-action regret increments that update the table.

---

### BBR-Bot — Bayesian Best Response

**What it is:** An agent that models each opponent's hand strength as a probability distribution and plays the action that maximises expected value against those beliefs.

**How it works:**

1. Each opponent starts with a **Gaussian prior** over hand strength: `μ = 0.50, σ² = 0.08`.
2. Every time an opponent acts, that action is mapped to an implied strength signal (fold → 0.20, check → 0.45, call → 0.52, raise → 0.75). A **conjugate Bayesian update** shifts the posterior:

   ```
   μ_new = (τ² · μ_prior + σ² · signal) / (σ² + τ²)
   σ²_new = (σ² · τ²) / (σ² + τ²)
   ```

   where `τ²` is the likelihood noise variance (0.05). The posterior variance shrinks with each observation.
3. The agent's own hand strength is estimated via Monte Carlo simulation (random rollouts against random opponent hands).
4. Expected value is computed for each legal action using both the agent's strength and the posterior mean opponent strength; the **best response** action (highest EV) is taken.

---

### MAP-Bot — Bayesian MAP Response

**What it is:** An agent that uses a Dirichlet-categorical model over opponent hand-strength buckets and plays optimally against the **maximum a posteriori** (most likely) estimate.

**How it works:**

1. Each opponent's hand is modelled as a categorical distribution over six strength buckets (Very Weak → Very Strong). The prior is a symmetric **Dirichlet** with `α = [2, 2, 2, 2, 2, 2]`.
2. A calibrated **likelihood table** `P(action | bucket)` encodes how likely each action is given each hand bucket:

   | Action | Very Weak | Weak | Below Avg | Average | Strong | Very Strong |
   |--------|-----------|------|-----------|---------|--------|-------------|
   | Fold   | 0.55 | 0.40 | 0.25 | 0.12 | 0.05 | 0.02 |
   | Check  | 0.30 | 0.35 | 0.35 | 0.25 | 0.15 | 0.08 |
   | Call   | 0.12 | 0.20 | 0.30 | 0.40 | 0.40 | 0.30 |
   | Raise  | 0.03 | 0.05 | 0.10 | 0.23 | 0.40 | 0.60 |

3. After each opponent action the Dirichlet `α` vector is updated proportionally to the likelihood row, tightening the posterior around the most consistent bucket.
4. The **MAP bucket** (`argmax αᵢ`) and posterior mean strength are derived, and a decision tree selects the action that maximises EV against that estimate — factoring in pot odds, positional advantage, and hand strength relative to the estimated opponent range.

---

## UI Overview

- The screen refreshes before every player's action so the state is always current.
- AI agents print their **full reasoning** — strategy distributions, posterior beliefs, EV estimates, and the chosen logic — so you can follow along.
- The game ends when only one player has chips remaining, or you choose to stop. Players are eliminated as they reach 0 chips.
