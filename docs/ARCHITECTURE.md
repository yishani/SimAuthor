# A tour of the code

`simauthor/` is about 1,400 lines of general Python, plus the built-in evaluators in `simauthor/evaluators/`. This page maps each part of the
method to the file that implements it, and says what you might change there.
It is meant as a starting point for building your own simulator-authoring
harness on top of SimAuthor.

```
recordings ──► evaluator ◄── outputs ◄── run ◄── program ◄── model
                  │                                   ▲
                  └── score + report ──► select ──► revise
```

| Step | File | What it does | What you might change |
|---|---|---|---|
| Command line | `cli.py` | `run`, `generate`, `check`, `evaluate`; checks the reference recordings before any model call; stores a run's settings so `--resume` can continue it | new commands, defaults |
| Blueprint and S(0) | `initialize.py` | one call writes the scientific blueprint (or use yours: `--blueprint notes.md`), another the first program; S(0) is kept only if it runs and writes the right number of records | skip or replace the blueprint; seed the run with your own S(0) (put it in `run/candidates/script_000.py`) |
| The loop | `author.py` (`author()` = all of `simauthor run`, for Python) | select → revise → run → score → keep; counts attempts so a run can stop and resume at any time | what the model sees; when a program is rejected; parallel attempts |
| Selection | `tree.py` | flat PUCT over score ranks; every program stays eligible | other selection rules |
| Mechanisms | `library.py` | names each change that raised the score by `--min-delta` and shows the recent ones in later prompts | what counts as a mechanism; how many are shown |
| Evaluator | `evaluator.py`, `evaluators/` | the interface (score, report, output contract, figure); the built-in audio evaluator and a template | your own signal type and notion of "close" (see [simauthor/evaluators/](../simauthor/evaluators)) |
| Models | `llm.py` | Gemini, any OpenAI-compatible endpoint (DeepSeek, OpenAI, OpenRouter, vLLM), and an offline mock; retries temporary errors, stops on the others | another backend: subclass `Client` and implement `_request` |
| Running code | `runner.py` | extracts the program from a reply, sets its `OUTPUT_DIR` and `N_SAMPLES`, runs it without your API keys, with a timeout, and checks it wrote the right number of records; Ctrl-C stops it too | a container or VM for stronger isolation |
| Prompts | `prompts/*.md` | blueprint, S(0), revision, mechanism naming | the wording; your domain's conventions |

## Prompts

The prompts are plain markdown with `{placeholders}`, filled verbatim:

- `blueprint.md`: condition, signal, and what to describe (`Evaluator.knowledge`)
- `root.md`: condition, signal, output contract (`Evaluator.contract`)
- `refine.md`: blueprint, contract, the parent program, the evaluator's report on it, the mechanism library; a comparison figure is attached when the evaluator draws one and the model accepts images
- `mechanism.md`: the diff of an improving edit

SimAuthor adds one line to every contract, asking for top-level `OUTPUT_DIR`
and `N_SAMPLES` constants, so `simauthor generate` can redirect and resize any
authored program.

## What a run leaves behind

```
runs/my_task/
  initialization/scientific_blueprint.md, script_000.py
  run/
    candidates/script_NNN.py      every program, exactly as it ran
    tree.json                     score, report, parent and visits of each kept program
    mechanism_library.json        named improving changes
    visual/node_NNN.png           the figure the model saw for each program
    logs/trace_*.jsonl            every prompt and reply
    run_config.json, run_stats.json, usage.json
```

## Safety

Model-written programs run as ordinary Python processes with your user rights.
SimAuthor runs each one in its own output folder, removes variables whose
names contain KEY, TOKEN, SECRET, PASSWORD or CREDENTIAL from its environment,
and kills it after 10 minutes. That is not a sandbox: run SimAuthor in a
container or VM if you need one.

## Things to try

- **Another signal.** Write an evaluator; nothing else changes.
- **Another model.** `--model deepseek-v4-pro`, or any OpenAI-compatible name
  with `OPENAI_BASE_URL`.
- **Cheaper runs.** `--quick` (20 attempts), `--no-blueprint`, fewer
  `--num-samples` if your evaluator is stable with fewer records.
- **Your own knowledge.** Write what you know about the condition in a markdown
  file and pass `--blueprint notes.md`. In the paper's ablation (one seed per
  task), a minimal stub instead of the blueprint lowered the final score on
  COPD, AF and LQT, matched it on VSD and WPW and raised it on AS; every run
  still improved substantially on its first program.
- **An existing simulator as the start.** Copy your program to
  `<out>/initialization/script_000.py` before `simauthor run`; it is used as
  S(0) instead of one the model writes. It must follow the evaluator's output
  contract (top-level `OUTPUT_DIR` and `N_SAMPLES`, files in the stated format).
  This was not evaluated in the paper.

The paper's ECG and PPG evaluators, its other five simulators, baselines and
analyses are in [`paper/`](../paper); they are not part of the package.
