# Contributing to spotlight-lab

Please open an issue describing the expected behavior, observed behavior and installed versions. Use a minimal synthetic fixture, never a real trace. Discuss proposed contributions with the maintainer before submitting code; original work is not open-source licensed.

Keep changes scoped and run the [development checks](README.md#development). Note any skipped native or TLS tests. Do not introduce live account, paid API or private dataset requirements into tests. For ranking experiments keep all related agent sessions together and report coverage, exclusions and recovery costs.

## Release preparation

Update the recorder version in `spotlight/extension/package.json` and examples. Push a matching `vX.Y.Z` tag only with maintainer approval. CI tests the checkout, checks tag/version equality and uploads a five-file archive and SHA-256 checksum as workflow artifacts. Inspect those artifacts before creating a GitHub release manually. CI does not publish releases or packages.
