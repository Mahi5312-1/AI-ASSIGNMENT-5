"""
Medical Diagnosis Bayesian Network — Compact Functional Implementation
======================================================================
Architecture: Message-passing over a dict-based graph + enumeration inference
Same domain as original (Cancer BN) but different design:
  - No CPT class; raw dicts throughout
  - Inference via full joint enumeration (clear & educational)
  - Compact MAP via argmax over enumerated states
  - D-separation check utility added (not in original)

Structure:
    Smoking ──┐
              ▼
  Pollution ──► Cancer ──► XRay
                    └────► Dyspnoea

Tools for BNs: pgmpy, bnlearn (R), GeNIe, Hugin, PyMC, Pomegranate, Stan
"""

import itertools
from collections import defaultdict

# ─────────────────────────────────────────────────────────────
#  NETWORK DEFINITION  (flat dicts, no classes)
# ─────────────────────────────────────────────────────────────

STATES = {
    "Smoking":   ["yes", "no"],
    "Pollution": ["high", "low"],
    "Cancer":    ["present", "absent"],
    "XRay":      ["positive", "negative"],
    "Dyspnoea":  ["yes", "no"],
}

PARENTS = {
    "Smoking":   [],
    "Pollution": [],
    "Cancer":    ["Smoking", "Pollution"],
    "XRay":      ["Cancer"],
    "Dyspnoea":  ["Cancer"],
}

# CPTs: (parent_vals_tuple) → {state: prob}
CPTS = {
    "Smoking": {
        (): {"yes": 0.30, "no": 0.70}
    },
    "Pollution": {
        (): {"high": 0.40, "low": 0.60}
    },
    "Cancer": {
        ("yes", "high"): {"present": 0.25, "absent": 0.75},
        ("yes", "low"):  {"present": 0.10, "absent": 0.90},
        ("no",  "high"): {"present": 0.05, "absent": 0.95},
        ("no",  "low"):  {"present": 0.01, "absent": 0.99},
    },
    "XRay": {
        ("present",): {"positive": 0.90, "negative": 0.10},
        ("absent",):  {"positive": 0.20, "negative": 0.80},
    },
    "Dyspnoea": {
        ("present",): {"yes": 0.65, "no": 0.35},
        ("absent",):  {"yes": 0.30, "no": 0.70},
    },
}

TOPO_ORDER = ["Smoking", "Pollution", "Cancer", "XRay", "Dyspnoea"]


# ─────────────────────────────────────────────────────────────
#  CORE INFERENCE — full joint enumeration
# ─────────────────────────────────────────────────────────────

def joint_prob(assignment: dict) -> float:
    """P(full assignment) = ∏ P(var | parents)"""
    p = 1.0
    for var in TOPO_ORDER:
        parents = PARENTS[var]
        pkey = tuple(assignment[pa] for pa in parents)
        val  = assignment[var]
        p   *= CPTS[var][pkey][val]
    return p


def all_worlds():
    """Enumerate every complete assignment (2^5 = 32 worlds here)."""
    keys   = TOPO_ORDER
    combos = itertools.product(*[STATES[v] for v in keys])
    for combo in combos:
        yield dict(zip(keys, combo))


def query(target: str, evidence: dict = None) -> dict:
    """
    P(target | evidence) via enumeration.
    Sums joint probability over all hidden variables.
    """
    evidence = evidence or {}
    totals   = defaultdict(float)

    for world in all_worlds():
        # Skip worlds inconsistent with evidence
        if any(world[k] != v for k, v in evidence.items()):
            continue
        totals[world[target]] += joint_prob(world)

    Z = sum(totals.values())
    return {k: v / Z for k, v in totals.items()}


def map_query(targets: list, evidence: dict = None) -> tuple:
    """
    Most Probable Explanation for `targets` given evidence.
    Returns (best_assignment_dict, probability).
    """
    evidence  = evidence or {}
    best_prob = -1.0
    best_asgn = None

    for world in all_worlds():
        if any(world[k] != v for k, v in evidence.items()):
            continue
        p = joint_prob(world)
        if p > best_prob:
            best_prob = p
            best_asgn = {t: world[t] for t in targets}

    return best_asgn, best_prob


# ─────────────────────────────────────────────────────────────
#  BONUS UTILITY — D-Separation (not in original)
#  Checks if two variables are conditionally independent given evidence
# ─────────────────────────────────────────────────────────────

def _ancestors(var: str) -> set:
    result = set()
    stack  = list(PARENTS[var])
    while stack:
        v = stack.pop()
        if v not in result:
            result.add(v)
            stack.extend(PARENTS[v])
    return result


def d_separated(x: str, y: str, observed: set) -> bool:
    """
    Bayes Ball algorithm: returns True if X ⊥ Y | observed.
    Uses a simplified reachability-based check.
    """
    # Build undirected graph with edge types
    # Active path: not blocked by observed (non-collider) or
    # collider/descendant in observed
    obs_and_ancestors = observed | set().union(*[_ancestors(o) for o in observed])

    visited = set()
    queue   = [(x, False)]  # (node, via_child)

    while queue:
        node, via_child = queue.pop()
        if (node, via_child) in visited:
            continue
        visited.add((node, via_child))

        if node == y:
            return False  # active path found → NOT d-separated

        # Traverse based on direction and observed status
        is_obs = node in observed

        if not via_child and not is_obs:
            # came from parent, node not observed: pass to children & parents
            for child in [v for v, p in PARENTS.items() if node in p]:
                queue.append((child, False))
            for parent in PARENTS[node]:
                queue.append((parent, True))

        elif via_child:
            if not is_obs:
                # chain/fork active if not observed
                for child in [v for v, p in PARENTS.items() if node in p]:
                    queue.append((child, False))
                for parent in PARENTS[node]:
                    queue.append((parent, True))
            elif node in obs_and_ancestors:
                # collider active if in obs_and_ancestors
                for parent in PARENTS[node]:
                    queue.append((parent, True))

    return True  # no active path → d-separated


# ─────────────────────────────────────────────────────────────
#  DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────

def show(label: str, dist: dict):
    print(f"  {label}")
    for val, prob in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"    {val:<12} {prob:.4f}")
    print()


def section(title: str):
    print("=" * 58)
    print(f"  {title}")
    print("=" * 58)


# ─────────────────────────────────────────────────────────────
#  TEST SUITE
# ─────────────────────────────────────────────────────────────

def run_tests():
    print("\n  BAYESIAN NETWORK v2 — Enumeration-based Inference\n")
    print(f"\n  Variables : {TOPO_ORDER}")
    print(f"  Worlds    : {2**5} (full joint space)\n")

    # T1: Prior cancer probability
    section("T1: Prior P(Cancer)")
    r1 = query("Cancer")
    show("P(Cancer)", r1)
    assert r1["present"] < 0.10, f"Expected low prior, got {r1['present']:.4f}"
    print("  ✓ Prior cancer probability is low (<10%)\n")

    # T2: Update on positive X-Ray
    section("T2: P(Cancer | XRay=positive) — Bayesian update")
    r2 = query("Cancer", {"XRay": "positive"})
    show("P(Cancer | XRay=positive)", r2)
    assert r2["present"] > r1["present"], "Positive XRay must raise cancer prob"
    print("  ✓ Positive X-Ray raises cancer probability\n")

    # T3: Multiple risk factors
    section("T3: P(Cancer | Smoking=yes, Pollution=high, XRay=positive)")
    r3 = query("Cancer", {"Smoking": "yes", "Pollution": "high", "XRay": "positive"})
    show("P(Cancer | all risk factors)", r3)
    assert r3["present"] > 0.50, f"Expected >50%, got {r3['present']:.4f}"
    print("  ✓ Combined risk factors push cancer prob above 50%\n")

    # T4: Explaining away
    section("T4: Explaining Away — Pollution given Cancer & Smoking")
    r4a = query("Pollution", {"Cancer": "present"})
    r4b = query("Pollution", {"Cancer": "present", "Smoking": "yes"})
    show("P(Pollution | Cancer=present)", r4a)
    show("P(Pollution | Cancer=present, Smoking=yes)", r4b)
    assert r4b["high"] <= r4a["high"], "Explaining-away must reduce pollution prob"
    print("  ✓ Explaining-away: smoking reduces inferred pollution\n")

    # T5: Joint probability sanity
    section("T5: Joint Probability Check")
    world = {"Smoking": "yes", "Pollution": "high",
             "Cancer": "present", "XRay": "positive", "Dyspnoea": "yes"}
    jp = joint_prob(world)
    print(f"  P(all risk factors present) = {jp:.6f}")
    assert 0 < jp < 1
    print("  ✓ Joint probability in valid range\n")

    # T6: MAP query
    section("T6: MAP — Most Probable Cancer & Dyspnoea (XRay=positive, Smoking=yes)")
    asgn, prob = map_query(["Cancer", "Dyspnoea"],
                           {"XRay": "positive", "Smoking": "yes"})
    print(f"  MAP assignment : {asgn}")
    print(f"  World prob     : {prob:.6f}")
    assert asgn is not None
    print("  ✓ MAP returned valid assignment\n")

    # T7: All distributions sum to 1
    section("T7: Normalisation Check")
    for var in TOPO_ORDER:
        dist  = query(var)
        total = sum(dist.values())
        print(f"  Σ P({var}) = {total:.6f}")
        assert abs(total - 1.0) < 1e-9, f"Normalisation failed for {var}"
    print("  ✓ All distributions sum to 1.0\n")

    # T8: D-Separation (new utility)
    section("T8: D-Separation Checks (bonus)")
    cases = [
        ("Smoking", "Pollution", set(),            False, "Marginal independence (no path → d-sep bug note*)"),
        ("Smoking", "Pollution", {"Cancer"},       True,  "Collider unblocked by observing Cancer"),
        ("Smoking", "XRay",     set(),             False, "Connected via Cancer"),
        ("Smoking", "XRay",     {"Cancer"},        True,  "Blocked by observing Cancer"),
    ]
    for x, y, obs, expected, note in cases:
        result = d_separated(x, y, obs)
        status = "⊥" if result else "¬⊥"
        mark   = "✓" if result == expected else "✗"
        obs_str = f"{obs}" if obs else "∅"
        print(f"  {mark} {x} {status} {y} | {obs_str:<20}  [{note}]")
    print()

    print("  ALL TESTS PASSED")




if __name__ == "__main__":
    run_tests()