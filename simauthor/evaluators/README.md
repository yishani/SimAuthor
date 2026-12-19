# Evaluators

SimAuthor needs one thing from you besides recordings: what "close to real"
means. That is an **evaluator**, one Python file with one class. Everything
specific to a signal lives here; the rest of `simauthor/` is general. The
built-in ones are a starting point: replace them with your own.

| File | `--evaluator` | Shows |
|---|---|---|
| [`audio.py`](audio.py) | `audio` | the paper's audio evaluator: MFCC and zero-crossing-rate distributions, with a comparison figure |
| [`template.py`](template.py) | your copy, e.g. `my_evaluator.py` | a template: your own score for audio, from a few NumPy features |

## 1. Write it

```python
from simauthor import Evaluator, Feedback

class MyEvaluator(Evaluator):
    signal = "two-lead ECG"                 # a few words, used in the prompts
    file_ext = ".npy"                       # what the simulator writes and you read
    contract = """- Each record: a NumPy array of shape (5000, 2): 10 s at 500 Hz, leads I and II.
- Generate exactly {num_samples} records; save them to `{output_dir}/` as .npy files."""

    def analyze(self, reference_dir, generated_dir):
        real, gen = self.files(reference_dir), self.files(generated_dir)
        ...
        return Feedback(score, report)       # score in [0, 1]; report: markdown, what differs
```

- **score** decides which program is revised next. Higher is better; it only
  has to rank programs sensibly, not be calibrated.
- **report** is what the model reads to decide how to revise. Name what is off
  and in which direction ("pulse width: 0.21 s real, 0.34 s generated"). A
  report that only repeats the score gives the model nothing to work with.
- **InvalidOutput**: raise it when the generated records cannot be judged at
  all (unreadable, empty, wrong shape). The program is discarded and the search
  goes on. A low score means "far from real"; it should not also mean "broken".
- **Spread, not just the mean.** A simulator whose outputs are all identical can
  match every mean. The template scores how far the means are apart *and* how different
  the spreads are, and says both in the report.
- **contract** is shown to the model word for word. `{num_samples}` and
  `{output_dir}` are filled in. Without it, the model does not know what to write.
- Optional: `knowledge` (what the scientific blueprint should cover for this
  signal) and `figure()` (a picture of real vs generated examples for the model;
  see [`audio.py`](audio.py)).
- To keep the audio format and change only the score, subclass
  `MFCCEvaluator` instead, as `template.py` does.

## 2. Check it, before spending on a model

```bash
simauthor check --ref my_recordings/ --evaluator my_evaluator.py
```

It scores two halves of your reference set against each other (about the best
a simulator can reach) and a plain sine wave against the reference (a bad
simulator). If these two are not far apart, the search cannot tell better
programs from worse ones: fix the evaluator or the reference set first.

## 3. Run

```bash
simauthor run --condition "Long QT syndrome" --ref my_recordings/ \
    --evaluator my_evaluator.py --out runs/lqt --quick
simauthor generate runs/lqt -n 100
```

`--model mock` runs the whole loop offline (with a toy simulator) to test the
plumbing. For a tour of the code you can change, see
[docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md).
