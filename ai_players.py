"""
ai_players.py
Three AI poker agents:
  1. CFRPlayer          – Counterfactual Regret Minimization
  2. BayesianBBRPlayer  – Bayesian Best Response
  3. BayesianMAPPlayer  – Bayesian Maximum A Posteriori Response
"""

import random
import math
from collections import defaultdict
from poker_engine import hand_strength_mc

# ─────────────────────────────────────────────────────────────────────────────
# BASE
# ─────────────────────────────────────────────────────────────────────────────
class BaseAIPlayer:
    def __init__(self, player_state):
        self.state = player_state

    def decide(self, game_state, valid_actions):
        """Return ((action, amount), description_str)."""
        raise NotImplementedError

    def observe_action(self, opponent_name: str, action: str, game_state):
        """Called when we observe an opponent's action. Override as needed."""
        pass

    # ── helpers ───────────────────────────────────────────────────────────
    def _to_call(self, game_state) -> int:
        return game_state.current_bet - self.state.current_bet

    def _hand_strength(self, game_state, sims: int = 200) -> float:
        active_opponents = sum(
            1 for p in game_state.players
            if p.name != self.state.name and not p.folded
        )
        return hand_strength_mc(
            self.state.hole_cards,
            game_state.community_cards,
            num_opponents=max(1, active_opponents),
            sims=sims,
        )

    def _action_types(self, valid_actions) -> list:
        return list(dict.fromkeys(a for a, _ in valid_actions))


# ─────────────────────────────────────────────────────────────────────────────
# 1. COUNTERFACTUAL REGRET MINIMIZATION (CFR)
# ─────────────────────────────────────────────────────────────────────────────
class CFRPlayer(BaseAIPlayer):
    """
    Simplified version of CFR.

    Information set: (street, hand_bucket, bet_pressure)
    Actions       : fold | check | call | raise

    Regret tables are updated after every decision using estimated
    counterfactual utilities, approximating the Nash-equilibrium regret-
    matching procedure.
    """

    BUCKET_THRESHOLDS = [0.20, 0.35, 0.50, 0.65, 0.80]
    BUCKET_LABELS     = ['Very Weak (0–20%)',
                         'Weak (20–35%)',
                         'Below Average (35–50%)',
                         'Above Average (50–65%)',
                         'Strong (65–80%)',
                         'Very Strong (80–100%)']

    def __init__(self, player_state):
        super().__init__(player_state)
        # regrets[info_set][action]       = cumulative counterfactual regret
        # strategy_sum[info_set][action]  = cumulative strategy weight
        self.regrets      = defaultdict(lambda: defaultdict(float))
        self.strategy_sum = defaultdict(lambda: defaultdict(float))

    # ── info-set construction ─────────────────────────────────────────────
    def _bucket(self, strength: float) -> int:
        for i, t in enumerate(self.BUCKET_THRESHOLDS):
            if strength < t:
                return i
        return len(self.BUCKET_THRESHOLDS)

    def _info_set(self, game_state, strength: float) -> tuple:
        bucket       = self._bucket(strength)
        to_call      = self._to_call(game_state)
        pressure     = ('none' if to_call == 0
                         else 'small' if to_call <= 50
                         else 'large')
        return (game_state.current_street, bucket, pressure)

    # ── regret matching ───────────────────────────────────────────────────
    def _get_strategy(self, info_set: tuple, actions: list) -> dict:
        pos   = {a: max(0.0, self.regrets[info_set][a]) for a in actions}
        total = sum(pos.values())
        if total > 0:
            return {a: pos[a] / total for a in actions}
        return {a: 1.0 / len(actions) for a in actions}

    # ── counterfactual utility estimates ─────────────────────────────────
    def _cf_utility(self, action: str, strength: float,
                    game_state, to_call: int) -> float:
        pot = game_state.pot
        if action == 'fold':
            return -self.state.total_bet_this_round * 0.1
        if action == 'check':
            return pot * strength - pot * (1 - strength) * 0.3
        if action == 'call':
            if to_call == 0:
                return pot * strength
            return (pot + to_call) * strength - to_call
        if action == 'raise':
            raise_size = max(game_state.BIG_BLIND, int(pot * 0.75))
            return (pot + raise_size) * strength * 1.2 - raise_size * (1 - strength)
        return 0.0

    # ── decision ─────────────────────────────────────────────────────────
    def decide(self, game_state, valid_actions):
        strength  = self._hand_strength(game_state, sims=150)
        info_set  = self._info_set(game_state, strength)
        to_call   = self._to_call(game_state)
        actions   = self._action_types(valid_actions)
        strategy  = self._get_strategy(info_set, actions)

        # Sample action proportionally to strategy
        r = random.random()
        cumulative = 0.0
        chosen = actions[-1]
        for a in actions:
            cumulative += strategy[a]
            if r <= cumulative:
                chosen = a
                break

        # Compute raise amount
        amount = 0
        if chosen == 'raise':
            pot        = game_state.pot
            raise_size = max(game_state.BIG_BLIND * 2,
                             int(pot * (0.5 + strength)))
            raise_to   = game_state.current_bet + raise_size
            amount     = min(raise_to,
                             self.state.chips + self.state.current_bet)
        elif chosen == 'call':
            amount = to_call

        # Update regrets
        chosen_util = self._cf_utility(chosen, strength, game_state, to_call)
        for a in actions:
            cf = self._cf_utility(a, strength, game_state, to_call)
            self.regrets[info_set][a]      += cf - chosen_util
            self.strategy_sum[info_set][a] += strategy[a]

        desc = self._describe(chosen, amount, strength, strategy, game_state)
        return (chosen, amount), desc

    def _describe(self, action, amount, strength, strategy, game_state):
        bucket   = self._bucket(strength)
        strat_s  = ", ".join(f"{a}: {v:.0%}" for a, v in strategy.items())
        lines = [
            f"CFR Strategy distribution: [{strat_s}]",
            f"Hand bucket: {self.BUCKET_LABELS[bucket]}  (MC win rate: {strength:.1%})",
        ]
        if action == 'fold':
            lines.append("Regret analysis: folding minimises expected loss.")
        elif action == 'check':
            lines.append("Regret analysis: checking preserves equity at no cost.")
        elif action == 'call':
            lines.append(f"Regret analysis: calling {amount} — pot odds justify it.")
        elif action == 'raise':
            lines.append(f"Regret analysis: raising to {amount} — hand strength warrants aggression.")
        return "\n    ".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 2. BAYESIAN BEST RESPONSE (BBR)
# ─────────────────────────────────────────────────────────────────────────────
class BayesianBBRPlayer(BaseAIPlayer):
    """
    Maintains a Gaussian belief over each opponent's hand strength
    (mean μ, variance σ²) and plays the best response maximising
    expected value against those beliefs.

    Bayesian update rule (conjugate normal-normal with known variance):
      μ_new = (σ²_prior · x + τ² · μ_prior) / (σ²_prior + τ²)
    where x is the observed strength signal implied by the opponent's action
    and τ² is the likelihood noise variance.
    """

    ACTION_SIGNALS = {
        'fold':  0.20,
        'check': 0.45,
        'call':  0.52,
        'raise': 0.75,
    }
    LIKELIHOOD_VAR = 0.05   # τ²

    def __init__(self, player_state):
        super().__init__(player_state)
        # beliefs[name] = {'mu': float, 'var': float}
        self.beliefs = {}

    def _init_belief(self, name: str):
        if name not in self.beliefs:
            self.beliefs[name] = {'mu': 0.50, 'var': 0.08}

    def observe_action(self, opponent_name: str, action: str, game_state):
        """Bayesian update on observing opponent's action."""
        self._init_belief(opponent_name)
        b   = self.beliefs[opponent_name]
        x   = self.ACTION_SIGNALS.get(action, 0.5)
        τ2  = self.LIKELIHOOD_VAR
        σ2  = b['var']
        denom      = σ2 + τ2
        b['mu']    = (τ2 * b['mu'] + σ2 * x) / denom
        b['var']   = (σ2 * τ2) / denom        # posterior variance shrinks

    def _avg_opp_strength(self, game_state) -> float:
        vals = []
        for p in game_state.players:
            if p.name != self.state.name and not p.folded:
                self._init_belief(p.name)
                vals.append(self.beliefs[p.name]['mu'])
        return sum(vals) / len(vals) if vals else 0.50

    def _expected_value(self, action: str, my_str: float,
                        opp_str: float, game_state, to_call: int) -> float:
        pot      = game_state.pot
        win_prob = my_str / (my_str + opp_str + 1e-9)
        if action == 'fold':
            return -self.state.total_bet_this_round * 0.05
        if action == 'check':
            return pot * win_prob * 0.9
        if action == 'call':
            return (pot + to_call) * win_prob - to_call * (1 - win_prob)
        if action == 'raise':
            rsize = max(game_state.BIG_BLIND, int(pot * 0.75))
            return (pot + rsize) * win_prob * 1.1 - rsize * (1 - win_prob)
        return 0.0

    def decide(self, game_state, valid_actions):
        my_str  = self._hand_strength(game_state, sims=200)
        opp_str = self._avg_opp_strength(game_state)
        to_call = self._to_call(game_state)
        actions = self._action_types(valid_actions)

        ev      = {a: self._expected_value(a, my_str, opp_str, game_state, to_call)
                   for a in actions}
        best    = max(ev, key=lambda a: ev[a])

        amount  = 0
        if best == 'raise':
            pot      = game_state.pot
            rsize    = max(game_state.BIG_BLIND, int(pot * 0.75))
            raise_to = game_state.current_bet + rsize
            amount   = min(raise_to, self.state.chips + self.state.current_bet)
        elif best == 'call':
            amount = to_call

        desc = self._describe(best, amount, my_str, opp_str, ev, game_state)
        return (best, amount), desc

    def _describe(self, action, amount, my_str, opp_str, ev, game_state):
        ev_s = ", ".join(f"{a}: {v:+.1f}" for a, v in ev.items())
        lines = [
            f"Bayesian beliefs — My strength: {my_str:.1%}  |  Avg opp estimate: {opp_str:.1%}",
            f"EV per action: [{ev_s}]",
        ]
        detail = []
        for p in game_state.players:
            if p.name != self.state.name and not p.folded and p.name in self.beliefs:
                b = self.beliefs[p.name]
                detail.append(f"{p.name} μ={b['mu']:.2f} σ²={b['var']:.3f}")
        if detail:
            lines.append("Opponent posteriors: " + " | ".join(detail))

        if action == 'fold':
            lines.append("Best response: FOLD — all continuations have negative EV.")
        elif action == 'check':
            lines.append("Best response: CHECK — free card maximises expected equity.")
        elif action == 'call':
            lines.append(f"Best response: CALL {amount} — positive EV vs. opponent range.")
        elif action == 'raise':
            lines.append(f"Best response: RAISE to {amount} — maximise value over weak range.")
        return "\n    ".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 3. BAYESIAN MAP RESPONSE (MAP)
# ─────────────────────────────────────────────────────────────────────────────
class BayesianMAPPlayer(BaseAIPlayer):
    """
    Uses a Dirichlet-categorical model over hand-strength buckets.

    For each opponent the posterior Dirichlet α-vector is updated via a
    likelihood table P(action | bucket).  The MAP bucket (argmax α_i) is
    then used to derive an opponent strength point-estimate, and the agent
    picks the action that maximises expected utility against that estimate.
    """

    NUM_BUCKETS     = 6
    BUCKET_STRENGTHS = [0.10, 0.275, 0.425, 0.575, 0.725, 0.90]
    BUCKET_LABELS    = ['Very Weak', 'Weak', 'Below Avg',
                        'Average',   'Strong',  'Very Strong']

    # P(action | bucket)
    LIKELIHOOD = {
        'fold':  [0.55, 0.40, 0.25, 0.12, 0.05, 0.02],
        'check': [0.30, 0.35, 0.35, 0.25, 0.15, 0.08],
        'call':  [0.12, 0.20, 0.30, 0.40, 0.40, 0.30],
        'raise': [0.03, 0.05, 0.10, 0.23, 0.40, 0.60],
    }

    def __init__(self, player_state):
        super().__init__(player_state)
        # alpha[name] = [float] * NUM_BUCKETS  (Dirichlet concentration params)
        self.alpha = {}

    def _init_alpha(self, name: str):
        if name not in self.alpha:
            self.alpha[name] = [2.0] * self.NUM_BUCKETS   # uniform prior

    def observe_action(self, opponent_name: str, action: str, game_state):
        """Update posterior Dirichlet via Bayesian likelihood weighting."""
        self._init_alpha(opponent_name)
        lhood = self.LIKELIHOOD.get(action, [1 / self.NUM_BUCKETS] * self.NUM_BUCKETS)
        total = sum(lhood)
        for i in range(self.NUM_BUCKETS):
            self.alpha[opponent_name][i] += lhood[i] / total * 2.0

    def _map_bucket(self, name: str) -> int:
        self._init_alpha(name)
        a = self.alpha[name]
        return a.index(max(a))

    def _posterior_strength(self, name: str) -> float:
        self._init_alpha(name)
        a     = self.alpha[name]
        total = sum(a)
        return sum(a[i] / total * self.BUCKET_STRENGTHS[i]
                   for i in range(self.NUM_BUCKETS))

    def _opp_estimates(self, game_state) -> dict:
        est = {}
        for p in game_state.players:
            if p.name != self.state.name and not p.folded:
                self._init_alpha(p.name)
                est[p.name] = {
                    'map_bucket': self._map_bucket(p.name),
                    'strength':   self._posterior_strength(p.name),
                }
        return est

    def decide(self, game_state, valid_actions):
        my_str  = self._hand_strength(game_state, sims=200)
        est     = self._opp_estimates(game_state)
        to_call = self._to_call(game_state)
        actions = self._action_types(valid_actions)
        pot     = game_state.pot

        avg_opp = (sum(v['strength'] for v in est.values()) / len(est)
                   if est else 0.50)
        advantage   = my_str - avg_opp
        pot_odds    = pot / max(to_call, 1)

        # Decision tree based on MAP posterior
        chosen, amount, logic = self._pick_action(
            my_str, avg_opp, advantage, pot_odds,
            game_state, actions, to_call, pot
        )

        desc = self._describe(chosen, amount, my_str, est, logic, advantage, game_state)
        return (chosen, amount), desc

    def _pick_action(self, my_str, avg_opp, advantage, pot_odds,
                     game_state, actions, to_call, pot):
        amount = 0

        def raise_to_amount(fraction):
            rsize    = max(game_state.BIG_BLIND, int(pot * fraction))
            raise_to = game_state.current_bet + rsize
            return min(raise_to, self.state.chips + self.state.current_bet)

        if my_str > 0.75 and 'raise' in actions:
            amount = raise_to_amount(0.75 + my_str * 0.5)
            return 'raise', amount, "MAP: premium hand → value raise"

        if my_str > 0.60 and advantage > 0.05:
            if to_call == 0:
                if 'raise' in actions:
                    amount = raise_to_amount(0.60)
                    return 'raise', amount, "MAP: strong hand, no cost → semi-bluff raise"
                return 'check', 0, "MAP: strong hand, no cost → check to trap"
            if pot_odds >= 2.5 or advantage > 0.15:
                return 'call', to_call, "MAP: positive EV call vs estimated range"

        if my_str > 0.45 and to_call == 0:
            return 'check', 0, "MAP: marginal strength → free check"

        if my_str > 0.35 and pot_odds > 3.5:
            return 'call', to_call, "MAP: pot odds justify speculative call"

        if to_call > 0 and 'fold' in actions:
            return 'fold', 0, "MAP: hand too weak to call at these odds"

        if 'check' in actions:
            return 'check', 0, "MAP: check to get free information"

        return 'call', to_call, "MAP: marginal call (no better option)"

    def _describe(self, action, amount, my_str, est, logic, advantage, game_state):
        lines = [
            f"MAP estimation — My strength: {my_str:.1%}  |  Advantage: {advantage:+.2f}",
        ]
        for name, e in est.items():
            lines.append(
                f"  {name}: MAP bucket = {self.BUCKET_LABELS[e['map_bucket']]} "
                f"(E[str] = {e['strength']:.2f})"
            )
        lines.append(f"Decision logic: {logic}")
        if action == 'fold':
            lines.append("Action: FOLD — posterior says opponents likely have better hands.")
        elif action == 'check':
            lines.append("Action: CHECK — see a free card, maintain hand equity.")
        elif action == 'call':
            lines.append(f"Action: CALL {amount} — MAP estimate makes this +EV.")
        elif action == 'raise':
            lines.append(f"Action: RAISE to {amount} — MAP estimate confirms significant edge.")
        return "\n    ".join(lines)
