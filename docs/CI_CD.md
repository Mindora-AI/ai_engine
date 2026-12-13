# CI and release delivery

The GitHub Actions workflow in `.github/workflows/engine-ci-cd.yml` validates the
engine on pushes to `main`, pull requests targeting `main`, version tags (`v*`), and
manual runs.

## Continuous integration

The workflow runs on Python 3.10, 3.11, and 3.12. It installs the lightweight API and
test dependencies from `requirements-dev.txt`, compiles `src/`, and runs
`python -m pytest tests -q`. It does not install model weights, GPU runtimes, or optional
Whisper/TTS assets.

## Continuous delivery

- A successful push to `main` produces a source ZIP artifact retained in GitHub Actions
  for 14 days. `git archive` includes tracked source and documentation; ignored model
  weights, audio, local environments, and untracked benchmark outputs are excluded.
- A successful push of a `v*` tag creates a GitHub Release with generated release notes
  and the corresponding source ZIP. The release job alone receives `contents: write`.

Create a release after CI passes:

```powershell
git tag -a v1.0.0 -m "MWIZERWA AI v1.0.0"
git push mindora v1.0.0
```

The same tag can be pushed to `origin` if that mirror should publish its own release.
The repository has no deployment host or runtime credentials configured, so this
pipeline delivers versioned source; it does not deploy a running API. The inference
deployment remains private and must use `MWIZERWA_API_MODE=provider` and a managed
`MWIZERWA_INTERNAL_API_KEY` as described in
[BACKEND_INFERENCE_INTEGRATION.md](BACKEND_INFERENCE_INTEGRATION.md).

The release workflow uses the repository-provided `GITHUB_TOKEN`. Confirm the repository
allows Actions to create releases with that token before publishing the first version
tag. No long-lived release secret is needed.
