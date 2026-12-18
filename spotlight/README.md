# Spotlight review

A review of how OMP's **Spotlight** works, and a plan for our own implementation that runs natively inside OMP.

- `01-review.md` — what Spotlight is, its architecture, wire protocol, shaping pipeline, and the knobs.
- `02-implementation-plan.md` — how we build our own version, natively in OMP: a four-step MVP (size gate, line
cap, seen-collapse, lexical window) plus a spill file and read-back footer, with the rest as later phases.
- `03-own-model.md` — how we make our own Spotlight *model*: the contract to satisfy, three routes from
"any chat model behind our own route" to a distilled local scorer, and the order of work.

Everything here was read from the omp 19.8.x sources on `github.com/can1357/oh-my-pi` (main branch) and the
published docs at `omp.sh/docs`. Local install: `C:\Users\local\AppData\Local\Tern\omp\bin\omp.exe`, version 19.8.2.

## The one-paragraph version

Spotlight is an **experiment-gated tool-output shaper and relevance ranker**. When
`spotlight.experiment.enabled: true`, every tool result the agent sees is rewritten before it reaches the model:
long source reads become outlines, docs fold to relevant sections, test logs cut to failures, data dumps compact
losslessly, lines the agent has already seen collapse, and anything still over budget is cut to the lines a
cloud model ranks most relevant to the call's intent. Cuts leave coordinate markers (`… [A-B]`, `↺ :A-B`,
`[cut: local://N.log]`) so the model can read the hidden lines back. The same ranker ranks `find` candidates and
scores transcript regions during compaction. It is off by default, needs a Stencil credential, and degrades to
deterministic unranked rules when the ranker is unavailable.
