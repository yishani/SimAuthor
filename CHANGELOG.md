# Changelog

## 1.1.0 (December 2026)

The public release that accompanies the ICLR 2027 paper.

- One general package, `simauthor/`: the method, with signal-specific code only
  in `simauthor/evaluators/`. Everything paper-specific (all runs, the ECG and
  PPG evaluators, the six simulators, baselines and analyses) moved to `paper/`.
- `simauthor run`, `generate`, `check` and `evaluate` commands, and `author()`
  for Python.
- Models: Gemini (default), DeepSeek, and any OpenAI-compatible API.
- `--blueprint` to use your own notes on the condition; a program placed as
  `initialization/script_000.py` is used as the first program.
- `simauthor check` tests an evaluator on your data before a run.
- A run that is stopped or fails can be continued with `--resume`; the first
  program is retried up to three times, and the notes are written only once.
- Model calls and tokens are reported at the end of each run.
- Safer runs: Ctrl-C also stops the running simulator, generated files that
  cannot be read are discarded instead of stopping the search, and API keys are
  removed from the simulator's environment.
- `.env` files may contain trailing comments.
- Offline tests and continuous integration.

## 1.0.0 (October 2026)

The code used for the paper's experiments.
