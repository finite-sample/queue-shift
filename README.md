# queue shift: update your classifier without overwhelming your queues

Suppose billing and technical support each have one slot. A new classifier sends both
tickets to billing. What would it cost in predicted accuracy to keep one ticket on each team?

Queue Shift assigns a batch of cases to queues. You specify how much extra work the teams
can take on and, optionally, how many previously correct decisions you are willing to risk.
Exchanging two cases can leave both workloads unchanged even if both decisions change.

Given the same movement and expected negative-flip budgets as a comparison assignment,
the optimizer achieves at least that assignment's score under the supplied probabilities.
Whether accuracy improves on new cases depends on the quality of those probabilities.
The simulations in the paper illustrate how to make the comparison for a given problem.

Read the current manuscript: [Queue Shift: Updating Classifiers Under a Staffing
Budget](paper/main.pdf).

## Install

For the solver alone, run `uv sync --no-dev` from the repository root. To reproduce the
paper, install the experiment and test dependencies as well.

```bash
uv sync --locked --all-groups --all-extras
```

The figures use Matplotlib. The lockfile pins [Pillow’s upstream fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08)
for a bug in the released version. Building it requires a C compiler and the
[libjpeg and zlib development files](https://pillow.readthedocs.io/en/stable/installation/building-from-source.html).

## Use the solver

```python
import numpy as np

from queue_shift import case_flip_weights, solve_assignment

candidate_probability = np.array(
    [
        [0.80, 0.15, 0.05],
        [0.25, 0.65, 0.10],
        [0.20, 0.30, 0.50],
    ]
)
incumbent_labels = np.array([0, 2, 1])

shift_only = solve_assignment(
    costs=1 - candidate_probability,
    incumbent_labels=incumbent_labels,
    move_budget=0,
)
print(shift_only.labels, shift_only.churn)  # [0 1 2] 2: a swap keeps totals

weights = case_flip_weights(
    candidate_probability, incumbent_labels, "expected_negative"
)
flip_limited = solve_assignment(
    costs=1 - candidate_probability,
    incumbent_labels=incumbent_labels,
    move_budget=0,
    flip_weights=weights,
    flip_budget=0.2,
)
# [0 2 1] 0.0: the swap would risk 0.1 + 0.3 = 0.4 expected negative flips
print(flip_limited.labels, flip_limited.flip_load)
```

The movement budget limits work added to queues beyond their incumbent loads. By default work is
counted in cases, and the budget equals half the L1 distance between the proposed and incumbent
queue-load vectors. A budget of zero preserves every incumbent queue total while allowing different
cases to fill those slots. Pass `queue_costs` to price a case in each queue, for example in average
handle hours or cost per case; the budget is then in hours or money:

```python
hours_per_case = np.array([0.5, 1.0, 4.0])
by_hours = solve_assignment(
    costs=1 - candidate_probability,
    incumbent_labels=incumbent_labels,
    move_budget=2.0,
    queue_costs=hours_per_case,
)
print(by_hours.labels, by_hours.workload_shift)  # [0 1 2] 0.0
```

Flip weights price a case leaving its incumbent queue. `"expected_negative"` weights a move by
the candidate's probability that the incumbent was right, so the weighted total is the expected
number of negative flips; `"churn"` counts every changed label. `flip_budget` caps the total
using a mixed-integer program. A penalty instead charges for each flip. With a common cost
per added case and no hard flip limit, the problem is a minimum-cost flow. Its queue prices
support the optimal assignment on this batch. Resolve ties jointly to respect the budget.
Reusing prices on a later batch can exceed that batch's budget.

## What would one extra slot buy?

Keep one slot on each team. Both tickets favor billing. The first does so with probability
0.95. Change only the second ticket's score and compare the predicted cost of keeping the
same staffing plan.

```python
import numpy as np
from queue_shift import solve_assignment

for billing in (0.51, 0.94):
    p = np.array([[0.95, 0.05], [billing, 1 - billing]])
    fixed = solve_assignment(1 - p, np.array([0, 1]), move_budget=0)
    extra = solve_assignment(1 - p, np.array([0, 1]), move_budget=1)
    gain = (fixed.objective - extra.objective) / len(p)
    print(f"{billing:.2f}  {extra.moved_load - fixed.moved_load}  {100 * gain:.1f}")
```

| Second ticket's billing probability | Extra slots used | Gain in mean model score (points) |
|---:|---:|---:|
| 0.51 | 1 | 1.0 |
| 0.94 | 1 | 44.0 |

In the first example, sending ticket two to technical support gives up 0.51 − 0.49
on one of two tickets. In the second it gives up 0.94 − 0.06. Neither number tells
you how often your tickets will be routed correctly.

## Replay your own batches

Use one row per case in the order it arrived, with the same queue order in both
probability matrices. Keep the cases that share a staffing decision together.
Fit the models on earlier data. For each later batch, supply the incumbent routes,
the comparison rule's probabilities, the candidate probabilities and the labels
that eventually arrived.

```python
from queue_shift import evaluate_matched_budget


def replay(incumbent, comparison, candidate, labels):
    result = evaluate_matched_budget(incumbent, comparison, candidate, labels)
    return {
        "slots_avoided": result["baseline_moved_load"] - result["joint_moved_load"],
        "predicted_gain_pp": result["joint_predicted_gain_pp"],
        "observed_gain_pp": result["joint_realized_gain_pp"],
        "change_in_negative_flips": result["joint_nfr_count"]
        - result["baseline_nfr_count"],
    }
```

Try two possible outcomes for the same three tickets. The comparison rule routes
them to queues 0, 1 and 0. The incumbent sends one ticket to each queue.

```python
comparison = np.eye(3)[[0, 1, 0]]
for actual in ([0, 1, 2], [0, 1, 0]):
    row = replay(incumbent_labels, comparison, candidate_probability, np.array(actual))
    print(
        row["slots_avoided"],
        round(row["predicted_gain_pp"], 1),
        round(row["observed_gain_pp"], 1),
    )
```

| Actual labels | Extra slots avoided | Predicted gain (points) | Observed gain (points) |
|---|---:|---:|---:|
| 0, 1, 2 | 1 | 10.0 | 33.3 |
| 0, 1, 0 | 1 | 10.0 | −33.3 |

The comparison routes each case to its highest-scoring queue. The joint assignment
can use up to its movement and expected flip totals. Labels enter the evaluation
after routing. A positive observed gain means more correct decisions. The observed
gain can be negative even when the model predicts an improvement.

Repeat over the batches you expect to handle. To study a change in demand, vary the
mix and size of those batches and rerun the comparison. Report how often a rule
exceeds each staffing limit along with the distribution of gains. To estimate hours,
use queue-specific handling times and compare `workload_shift` in hours. Turning
those hours into savings requires a staffing and pay model.

## Reproduce the paper

```bash
make reproduce
make paper
```

`make reproduce` reruns the oracle, estimated-model and queue-mix experiments and regenerates every table,
macro, and figure used by the manuscript. `make check` runs formatting checks, linting, tests,
formal adversarial checks, generated-output checks, and the paper build.

## Repository layout

```text
src/queue_shift/     Solver, evaluation, and simulation library
experiments/         Reproducible experiment and analysis entry points
tests/               Unit, brute-force, and adversarial tests
results/             Seeded raw results and computed summaries
paper/               Manuscript, generated tables, and figures
```

The current evidence is simulation based. The optimization guarantee is exact for the supplied
scores, while realized accuracy depends on probability quality. The paper states that distinction
and gives a probability-error bound.
