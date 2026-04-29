# Latent Topology Networks: A Plain-Language Summary

---

Every neural network you've ever used has the same fundamental problem:
it treats every connection as equally available for change, all the time.
Train it on cats, then train it on dogs, and the dog-learning quietly
degrades the cat-learning. This is called catastrophic forgetting, and
it's why AI systems deployed today mostly don't learn continuously —
they're trained once, frozen, and expensively retrained when the world
changes enough to matter.

The brain handles this differently, though exactly how remains contested.
What's well-established is that individual synapses don't just adjust
their strength — they can be structurally stabilized. A synapse that has
earned its place in a memory doesn't automatically get overwritten when
you learn something new. The topology of a memory is more persistent
than the strengths of individual connections.

We built a system that tries to import this principle into artificial
neural networks. Whether it fully captures what the brain is doing is
genuinely unclear. What we can say is that it works better than the
alternatives on the benchmarks we've tested, and the reason appears to
be structural rather than incidental.

---

## How It Works

Every connection starts silent — present but contributing nothing.
Connections earn their way into the active network by satisfying two
conditions simultaneously: the neurons they connect must be genuinely
co-active on the current input, and a global signal must indicate that
the input represents something the network hasn't reliably encoded
before. Neither condition alone is enough.

Once a connection accumulates enough of this joint evidence, it commits.
Its structure is sealed. Gradient descent continues adjusting its
numeric value, but the connection itself cannot be removed or repurposed.
New tasks recruit from the remaining silent connections without touching
committed ones. The committed connections from prior tasks are still
present and still participating — they just can't be structurally
evicted. New learning adds new connections; it doesn't displace old ones.
Old and new encodings coexist in the same network, sharing some nodes
and using different edges, with no mechanism for one to structurally
overwrite the other.

The process isn't binary. Connections spend time in a provisional state
while evidence accumulates, and a meaningful fraction — roughly 60-80%
in our experiments — return to silence before committing. The network
is exploring topology and discarding most candidates. What commits is
a small, selective subgraph.

Individual units in the network also get classified, over time, as
excitatory or inhibitory based on whether their activity consistently
helps or hurts the current objective. In early layers, about 35-40% of
committed units end up inhibitory in our experiments. This ratio appears
stable across tasks. We think it reflects something real about feature
detection — early layers need suppressive structure to sharpen
representations — but we haven't proven this causally.

---

## What Makes It Different

Existing approaches to catastrophic forgetting treat the symptom. Replay
methods store old training data and periodically re-expose the network
to it. Regularization methods penalize changes to weights that were
important for previous tasks. Architectural methods grow the network for
each new task. All of these are fighting gradient descent's tendency to
overwrite, with varying degrees of success and cost.

This system tries to address the cause: there's no structural distinction
in standard networks between connections committed to an existing
encoding and connections available for new learning. This system makes
that distinction explicit. A new task recruits from the available pool.
The committed pool isn't softly penalized against change — it's
structurally inaccessible to new recruitments.

The committed connections can still drift in value under gradient descent
from new tasks, which is why we combine structural commitment with a
standard regularization penalty applied only to committed connections.
The two mechanisms address different failure modes: structural commitment
prevents topology overwrite; regularization slows value drift. Neither
alone is sufficient. Both together outperform either alone on our
benchmarks.

---

## What the Results Actually Show

On a standard 5-task benchmark, the system matches the best existing
regularization method at roughly half the compute. On a 20-task visual
benchmark, it outperforms the same baseline by about 6 points, with the
gap growing as the number of tasks increases. We think this is because
structural protection compounds — each new task benefits from the
committed topologies of all previous tasks — but this is an
interpretation of the data, not a proven mechanism.

The system currently requires combining structural commitment with an
explicit regularization penalty to be competitive. Without the
regularization, structural commitment alone underperforms. This is a
limitation worth being honest about: the topology is protected but the
values are not, and value drift is a real source of forgetting even in
this system.

Native implementation on convolutional networks validates the provisional
mechanism — the return-to-silence behavior on raw visual features
behaves as the theory predicts. Accuracy on from-scratch visual training
is not yet competitive with pretrained baselines, which is partly a
compute limitation and partly a genuine open question about whether the
architecture's advantages carry to larger scale.

---

## What the Implications Might Be

The immediate application is any system that needs to keep learning
after deployment without forgetting what it already knows. The results
suggest this is achievable at substantially lower compute than current
methods, which matters if you're running these systems continuously.

The more speculative implication is about what learning is. Standard
deep learning finds the right numeric values for a fixed connection
structure. This system treats learning as finding the right structure,
and then optimizing values within it. Whether this distinction matters
at scale — whether topology is genuinely a more durable carrier of
knowledge than weight values — is an open and interesting question that
these results don't definitively answer. They suggest it might be.
That's worth pursuing.

The strongest framing for what this system does: it produces sparse,
structured networks that match dense performance at a fraction of the
compute, with the additional property that the discovered structure is
protected against overwriting. The continual learning results demonstrate
that protection directly. The efficiency results are why practitioners
would care.
