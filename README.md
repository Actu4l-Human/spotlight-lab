# spotlight-lab

Independent experiments in reducing tool output for [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi). The local shaper uses lexical scoring and recoverable cuts. It does not need Whiskers, network access, training data or a model checkpoint. It is experimental: a shorter result can still cost more tokens if the agent needs to read omitted lines.

## Try the local shaper

With OMP installed and upstream Spotlight disabled, run from this checkout in a POSIX shell:

```sh
SPOTLIGHT_EXT=1 omp --no-extensions -e ./spotlight/extension/spotlight-ext.ts
```

The default shapes eligible `grep` results only. OMP must be able to read its private spill directory. **Spills contain original tool output**, including possible secrets. See [configuration, recovery and PowerShell](spotlight/README.md).

## Choose the right component

- [Recorder and collector](spotlight/extension/README.md): optional observation of real OMP activity. The standalone collector forwards ranking requests to Stencil Cloud and handles real credentials. Neither component is needed to run the local shaper. Do not collect or train on data without authorization and applicable provider permissions.
- [Research notes](spotlight/01-review.md) and [design](spotlight/02-implementation-plan.md): upstream observations, implementation boundaries and evaluation criteria.
- [Model experiments](spotlight/model/RESULTS.md): historical results, not a production-quality comparison. Datasets and weights are intentionally excluded. Do not run `gen_data.py` as a setup step; it can make external requests.

## Development

Tested with Bun 1.4.2, Python 3.13, PyTorch 2.11 and OMP 19.8.2. OMP is optional for unit tests. Install Node.js 22 with npm for `npm ci`, and OpenSSL 3 for TLS tests. From a clean checkout, in a POSIX shell:

```sh
npm ci --ignore-scripts
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install numpy==2.5.5
bun ./node_modules/typescript/bin/tsc --noEmit --strict --target es2022 --module preserve --types node spotlight/extension/*.ts spotlight/model/replay.ts
bun test ./spotlight/extension/
python -B -m unittest discover -s spotlight/model -p 'test_*.py'
```

Dependency installation needs network access. Tests use synthetic fixtures and local listeners, not paid inference. Native integration tests require `omp` on PATH and otherwise skip. Use a disposable environment for native tests. No release archive should contain training data, certificates or tokens. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

## Rights and attribution

All rights reserved for original work. This repository is not offered under an open-source license. Third-party material retains its own terms; see [NOTICE](spotlight/extension/NOTICE). This is not an official OMP or Stencil product.
