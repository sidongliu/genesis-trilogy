"""Exact second implementation of priced posterior actuation.

Raw records independently check the depth-one compression experiment. Tree
posterior distributions are then built from symmetric binary evidence measures,
without importing any predecessor checker. No simulation or plotting is used.
"""

import itertools
import json
from collections import defaultdict
from fractions import Fraction as Q

RHO = Q(16, 25)
GAMMA = Q(9, 25)  # V=1, bath persistence .9, flip success 1, read sharpness .8
CHARGE = Q(1, 20)


def value(posterior, gamma=GAMMA, charge=CHARGE):
    return max(gamma * abs(posterior) - charge, Q(0))


def raw_compression():
    full = []
    coarse = defaultdict(lambda: [Q(0), Q(0)])
    for leaves in itertools.product([-1, 1], repeat=2):
        for records in itertools.product([-1, 1], repeat=4):
            masses = []
            for root in [-1, 1]:
                probability = Q(1, 8)
                for edge in range(2):
                    relation = root * leaves[edge]
                    for y in records[2 * edge:2 * edge + 2]:
                        probability *= (1 + RHO * relation * y) / 2
                masses.append(probability)
            weight = sum(masses)
            mean = (masses[1] - masses[0]) / weight
            full.append((mean, weight))
            signs = []
            for edge in range(2):
                ys = records[2 * edge:2 * edge + 2]
                signs.append([(ys[0], Q(1))] if ys[0] == ys[1]
                             else [(-1, Q(1, 2)), (1, Q(1, 2))])
            for (s0, p0), (s1, p1) in itertools.product(*signs):
                state = leaves + (s0, s1)
                for index in range(2):
                    coarse[state][index] += p0 * p1 * masses[index]
    assert sum(w for _, w in full) == 1
    assert sum(sum(x) for x in coarse.values()) == 1
    jf = sum(w * value(m) for m, w in full)
    jc = sum(sum(x) * value((x[1] - x[0]) / sum(x))
             for x in coarse.values())
    assert jf > jc
    return {"full_value_exact": str(jf), "sign_value_exact": str(jc),
            "full_value": float(jf), "sign_value": float(jc),
            "strict_value_gain": float(jf - jc)}, full


def edge_channel(distribution, amplitudes):
    result = defaultdict(Q)
    for mean, probability in distribution.items():
        for amplitude, chance in amplitudes.items():
            result[amplitude * mean] += probability * chance
    return dict(result)


def merge_binary(first, second):
    result = defaultdict(Q)
    for u, pu in first.items():
        for v, pv in second.items():
            density = 1 + u * v
            if density:
                result[(u + v) / density] += pu * pv * density
    assert sum(result.values()) == 1
    assert sum(m * p for m, p in result.items()) == 0
    return dict(result)


def tree_rows(raw_full):
    magnitude = 2 * RHO / (1 + RHO ** 2)
    amplitudes = {Q(0): (1 - RHO ** 2) / 2,
                  magnitude: (1 + RHO ** 2) / 2}
    full = {Q(-1): Q(1, 2), Q(1): Q(1, 2)}
    sign = dict(full)
    rows = []
    for depth in range(1, 4):
        incoming = edge_channel(full, amplitudes)
        full = merge_binary(incoming, incoming)
        incoming_sign = edge_channel(sign, {RHO: Q(1)})
        sign = merge_binary(incoming_sign, incoming_sign)
        if depth == 1:
            independent = defaultdict(Q)
            for m, p in raw_full:
                independent[m] += p
            assert full == dict(independent)
        full_value = sum(p * value(m) for m, p in full.items())
        sign_value = sum(p * value(m) for m, p in sign.items())
        assert full_value >= sign_value
        row = {"depth": depth, "full_states": len(full),
               "sign_states": len(sign),
               "full_risk": float((1 - sum(p * abs(m) for m, p in full.items())) / 2),
               "sign_risk": float((1 - sum(p * abs(m) for m, p in sign.items())) / 2),
               "full_action_value": float(full_value),
               "sign_action_value": float(sign_value)}
        rows.append(row)
    return rows


def actuation_check():
    largest = Q(0)
    for mean, sharpness, success, persistence in itertools.product(
            [Q(-9, 10), Q(-1, 4), Q(0), Q(3, 4)],
            [Q(1, 5), Q(4, 5)], [Q(2, 5), Q(1)], [Q(1, 2), Q(9, 10)]):
        orientation = 1 if mean >= 0 else -1
        world_mean = Q(0)
        activation = Q(0)
        for polarity, world, y, flip_success, noise in itertools.product([-1, 1], repeat=5):
            p = ((1 + polarity * mean) / 2) * Q(1, 2)
            p *= (1 + y * polarity * world * sharpness) / 2
            p *= success if flip_success == 1 else 1 - success
            p *= (1 + noise * persistence) / 2
            requested = orientation * y == -1
            result = world * (-1 if requested and flip_success == 1 else 1) * noise
            world_mean += p * result
            activation += p * requested
        residual = abs(world_mean - persistence * success * sharpness * abs(mean))
        largest = max(largest, residual)
        assert residual == 0 and activation == Q(1, 2)
    return {"posterior_control_world_residual_exact": str(largest),
            "requested_pulse_probability_exact": "1/2"}


def joint_feedback_check():
    count = 0
    distributions = [[Q(1, 4)] * 4,
                     [Q(0), Q(3, 5), Q(3, 10), Q(1, 10)],
                     [Q(1, 10), Q(1, 5), Q(3, 10), Q(2, 5)],
                     [Q(2, 5), Q(1, 10), Q(1, 10), Q(2, 5)]]
    states = list(itertools.product([1, -1], repeat=2))
    example = None
    for probabilities, sharpness, success, persistence in itertools.product(
            distributions, [Q(1, 5), Q(4, 5)], [Q(2, 5), Q(1)], [Q(1, 2), Q(9, 10)]):
        mean_u = sum(p * u for p, (u, w) in zip(probabilities, states))
        mean_w = sum(p * w for p, (u, w) in zip(probabilities, states))
        cross = sum(p * u * w for p, (u, w) in zip(probabilities, states))
        base_charge = Q(1, 100)
        pulse_charge = Q(2, 5)
        brute_values = {}
        for action in [-1, 1]:
            mean_after = Q(0)
            pulse_probability = Q(0)
            for (u, w), p in zip(states, probabilities):
                for y in [-1, 1]:
                    py = (1 + y * sharpness * u * w) / 2
                    requested = action * y == -1
                    mean_after += p * py * persistence * w * (1 - 2 * success * requested)
                    pulse_probability += p * py * requested
            benefit = (mean_after - persistence * mean_w) / 2
            brute_values[action] = benefit - base_charge - pulse_charge * pulse_probability
            expression = action * sharpness * (persistence * success * mean_u
                         + pulse_charge * cross) / 2
            expression -= persistence * success * mean_w / 2 + base_charge + pulse_charge / 2
            assert brute_values[action] == expression
            for y in [-1, 1]:
                normalization = (1 + y * sharpness * cross) / 2
                posterior = [p * (1 + y * sharpness * u * w) / 2 / normalization
                             for p, (u, w) in zip(probabilities, states)]
                expected_u = (mean_u + y * sharpness * mean_w) / (1 + y * sharpness * cross)
                expected_w = (mean_w + y * sharpness * mean_u) / (1 + y * sharpness * cross)
                expected_cross = (cross + y * sharpness) / (1 + y * sharpness * cross)
                assert sum(p * u for p, (u, w) in zip(posterior, states)) == expected_u
                assert sum(p * w for p, (u, w) in zip(posterior, states)) == expected_w
                assert sum(p * u * w for p, (u, w) in zip(posterior, states)) == expected_cross
            count += 1
        optimal = max(Q(0), *brute_values.values())
        closed = max(Q(0), sharpness * abs(persistence * success * mean_u + pulse_charge * cross) / 2
                     - persistence * success * mean_w / 2 - base_charge - pulse_charge / 2)
        assert optimal == closed
        if (mean_u, mean_w, cross, sharpness, success, persistence) == (
                Q(1, 5), Q(-2, 5), Q(-4, 5), Q(4, 5), Q(1), Q(9, 10)):
            assert brute_values[-1] == Q(13, 500) and brute_values[1] == Q(-43, 500)
            example = {"mean_u": float(mean_u), "mean_w": float(mean_w),
                       "cross": float(cross), "optimal_action": -1,
                       "value_exact": str(optimal)}
    assert example is not None
    return {"joint_laws_and_actions_checked": count,
            "net_value_and_filter_residual_exact": "0", "priced_action_example": example}


def main():
    comparison, raw_full = raw_compression()
    s = Q(512, 881)
    alpha = (2 * s - 1) / s
    lower = GAMMA * alpha - CHARGE
    assert lower == Q(647, 12800) and lower > 0
    # The square-moment bound applies at every depth; compare the bounds exactly.
    sign_factor = 2 * RHO ** 2
    depth = 1
    while GAMMA ** 2 * sign_factor ** depth >= lower ** 2:
        depth += 1
    assert depth == 20
    out = {"scope": "finite iid edge experiment, known exact leaf anchors, explicit fair-world feedback",
           "gamma_exact": str(GAMMA), "charge_exact": str(CHARGE),
           "uniform_full_value_floor_exact": str(lower),
           "uniform_full_value_floor": float(lower),
           "first_depth_certified_by_value_bounds": depth,
           "sign_value_upper_at_depth_20": float(GAMMA * float(sign_factor) ** 10),
           "raw_record_compression": comparison,
           "small_tree_exact_recursion": tree_rows(raw_full),
           "physical_actuation": actuation_check(),
           "joint_feedback": joint_feedback_check()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
