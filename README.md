<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
  <img src="docs/assets/logo.svg" width="120" alt="SimAuthor logo">
</picture>

# SimAuthor

**From some recordings to a simulator you can read and run.**

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=qxPLi2aZH7)
[![arXiv](https://img.shields.io/badge/arXiv-2610.06257-b31b1b.svg)](https://arxiv.org/abs/2610.06257)
[![Project page](https://img.shields.io/badge/project-page-1d3f8a.svg)](https://yishani.github.io/SimAuthor/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

Turn a few dozen recordings of one condition into a simulator that you can
read and run. A foundation model writes the simulator as Python code. SimAuthor
runs it, scores its output against your recordings and reports what differs;
the model then revises it one edit at a time. Every version is kept, the next
one to revise is chosen by score, and edits that helped are reused. Run the result
as often as you like to generate new recordings.

<p align="center">
  <img src="docs/assets/hero_loop.gif" width="100%" alt="Top: people with an ECG, a stethoscope and a watch, and their recordings. Below, as a reflection: the simulator's code and the recordings it generates.">
</p>

<p align="center"><a href="https://yishani.github.io/SimAuthor/">Project page</a> · <a href="#get-started">Get started</a> · <a href="#example-aortic-stenosis-start-to-finish">Example</a> · <a href="#simulate-your-own-recordings-start-to-finish">Your recordings</a> · <a href="#your-own-signal-or-evaluator">Your own evaluator</a> · <a href="#the-paper">Paper</a></p>

## How it works

A foundation model writes a simulator as code. SimAuthor runs it, compares its
output with the recordings and asks the model for one focused edit; every
version is kept and scored.

- **Blueprint**: the model's own notes on the condition, written once before the search.
- **Evaluator**: a score of how close the output is, and a report of what differs.
- **Search tree**: every version is kept; the next one to revise is chosen by score.
- **Refiner**: the model makes one focused edit, guided by the report.
- **Mechanism library**: edits that helped are named and offered to later edits.

<p align="center">
  <img src="docs/assets/fig/harness.jpg" width="100%" alt="The SimAuthor harness: search orchestrator, refiner, evaluator, scientific blueprint and mechanism library">
</p>

## Get started

Python 3.10 or newer, and a key for Gemini, DeepSeek or another OpenAI-compatible API.

```bash
git clone https://github.com/yishani/SimAuthor && cd SimAuthor
pip install -e ".[audio,llm]"
export GEMINI_API_KEY="your-key"
simauthor run --condition "Mitral regurgitation" --ref data/my_condition \
    --evaluator audio --out runs/my_condition --quick
simauthor generate runs/my_condition -n 10 --out samples/my_condition
```

`data/my_condition` is a folder of `.wav` recordings of one condition, and
`--condition` says in plain words what they show. The run first prints the
score of the model's first program, then one line per attempt; `--quick` stops
after 20. The last lines name the best program and the command to sample from
it. [Simulate your own recordings](#simulate-your-own-recordings-start-to-finish)
explains each step.

To hear a finished simulator first, run the one from the paper:

```bash
simauthor generate paper/simulators/AS/authored.py -n 3 --out samples/as
```

## Example: aortic stenosis, start to finish

This is one of the paper's runs (aortic stenosis, seed 3). Every program,
score and report is in [`paper/main/AS/seed3/`](paper/main/AS/seed3).

**The input.** 37 heart-sound recordings of aortic stenosis from the BMD-HS
dataset, the condition name "Aortic Stenosis", and the built-in audio
evaluator.

**The first program.** From the name alone, the model wrote a reasonable
textbook simulator: two heart sounds per beat and a diamond-shaped murmur
between them. It scored 0.14. The report showed why:

```
| Feature | Overlap | Mean Shift | Spread Ratio | Status |
| MFCC-6  |  0.0000 |   -6.794 σ |        0.878 | —      |
| ZCR     |  0.0000 |  +23.153 σ |        0.833 | —      |
- Worst overlap: MFCC-6 (overlap = 0.000).
- 6 under-diverse (outside 0.5×–2.0× range).
```

The output crossed zero far more often than real recordings (ZCR 23 standard
deviations too high), its spectrum had no or almost no overlap with the real one on 8 of 13 MFCCs, and
six features varied too little between samples.

**The path to the best program.** Of 100 attempts, the best came at attempt 31,
after five edits on one branch:

| Attempt | Score | What changed |
|---|---|---|
| 0 | 0.14 | first program |
| 20 | 0.14 | pink noise for the turbulent flow behind the murmur |
| 21 | 0.21 | a low-pass filter for the chest wall, removing unrealistic high frequencies |
| 24 | 0.42 | a slow baseline wander under the heart sounds |
| 26 | 0.51 | random frequencies for each component, so samples differ |
| 31 | 0.56 | lower cut-off frequencies for the murmur and the filters |

The four edits that raised the score by 0.02 or more were saved as mechanisms
and offered to later attempts.

<p align="center">
  <img src="docs/assets/as_run.png" width="100%" alt="Spectrogram and waveform of a sample from the first program (clean heart sounds with a murmur) and from the final program (heart sounds under a strong low-frequency wander)">
</p>

**What to notice.** The largest gain, at attempt 24, came from the baseline
wander, and the program says why: it "drastically reduces unrealistic ZCR".
The zero-crossing rate is one of the numbers the audio evaluator checks, and
in the final program's samples the wander dominates the heart sounds. The score
rose, but partly by pleasing the evaluator rather than by sounding more like
aortic stenosis. Because the program is readable, this is easy to find; a
better evaluator would prevent it (see [Your own signal or evaluator](#your-own-signal-or-evaluator)).

Listen to both ends of the run in your browser: a sample from the
[first program](https://yishani.github.io/SimAuthor/media/readme/as_first_program.mp3)
and from the
[final program](https://yishani.github.io/SimAuthor/media/readme/as_final_program.mp3)
(10 s each). Or generate your own:

```bash
simauthor generate paper/simulators/AS/root.py -n 3 --out samples/as_first
simauthor generate paper/simulators/AS/authored.py -n 3 --out samples/as_final
```

## Simulate your own recordings, start to finish

### 1. Prepare the recordings

```
my_project/
  data/
    my_condition/
      recording_001.wav
      recording_002.wav
      ...
```

- One folder per condition, with the `.wav` files directly inside it.
  Subfolders are not read. File and folder names are free. No labels or
  metadata file is needed, and nothing goes into the `simauthor/` source tree.
- A few dozen recordings is the intended size (the paper used 37 to 96 per
  task). At least 3 readable files are required.
- **Input format is flexible.** Any sample rate, mono or stereo, any length:
  recordings are loaded as mono and resampled to 16 kHz before comparison.
  Recordings of similar length to each other compare most cleanly.
- **Output format is fixed by the evaluator**, not by your data: the simulator
  is asked to write mono WAV files at 16 kHz, 10 seconds each.
- The recordings are only compared with the simulator's output. They are not
  used to train anything, are not uploaded by SimAuthor itself, and are not
  copied into the run folder. The figures shown to a vision-capable model do
  include spectrograms of a few of them.

### 2. Choose a model and add its key

| `--model` | Key | Notes |
|---|---|---|
| `gemini-3.1-pro-preview` (default) | `GEMINI_API_KEY` | the paper's model |
| `deepseek-v4-pro` | `DEEPSEEK_API_KEY` | text only, so no figures |
| any other name | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | any OpenAI-compatible API, including local servers |

Keys are read from the environment first, then from a file named `.env` in the
folder you run `simauthor` from. Copy [`.env.example`](.env.example) to `.env`
and fill in one line, for example `GEMINI_API_KEY=your-key`. A missing key
stops the run before any work, with a message naming the variable to set.

One attempt is one model call that rewrites the program, plus a short call when
an edit is kept as a mechanism. At the end of a run SimAuthor prints the number
of model calls and tokens; `runs/<name>/run/usage.json` keeps the running total.

### 3. Check the evaluator (optional)

```bash
simauthor check --ref data/my_condition --evaluator audio
```

It needs at least 6 recordings. It scores two halves of your recordings against each other (this should be
high, and is roughly the best any simulator can reach on your data) and your
recordings against a plain sine wave (this should be low). If the two are
close, the evaluator cannot tell good programs from bad ones on this data, and
the run will not get far. It uses no model.

### 4. Run

```bash
simauthor run --condition "..." --ref data/my_condition --evaluator audio --out runs/my_condition --quick
```

| Option | Meaning |
|---|---|
| `--condition` | What to simulate, as free text. |
| `--ref` | The folder of real recordings. |
| `--evaluator` | `audio` (built in), or the path to your own evaluator file. |
| `--out` | A new folder for this run. |
| `--quick` | 20 attempts. Without it, 100 (the paper's budget). |

<details>
<summary>More options</summary>

| Option | Default | Meaning |
|---|---|---|
| `--model NAME` | `gemini-3.1-pro-preview` | The model that writes the code. See [step 2](#2-choose-a-model-and-add-its-key). |
| `--iterations N` | 100, or 20 with `--quick` | Total attempts for the run. When resuming, it counts the attempts already made, so `--iterations 50` on a 20-attempt run adds 30. |
| `--num-samples N` | 100 | Recordings each program writes every time it is scored. More gives steadier scores and slower attempts. Not the number of attempts. |
| `--blueprint FILE` | none | A markdown file with your own notes on the condition, used in place of the notes the model writes. |
| `--no-blueprint` | off | No notes at all: the model gets only the condition name. |
| `--resume DIR` | | Continue an earlier run from where it stopped, with its original settings. Combine with `--iterations` to set the new total. |
| `--web-search` | off | Gemini only: let the model search the web while it writes. |
| `--c-puct X` | 0.25 | How often the search goes back to older, lower-scoring programs instead of the best one. |
| `--min-delta X` | 0.02 | How much an edit must raise the score to be saved as a named mechanism. |

</details>

The first steps write the model's notes on the condition and a first program,
S(0). Each later attempt revises one program and scores the result. Ctrl-C
stops safely; the run prints the command to continue.

`simauthor run --help` (and `--help` on `generate`, `check`, `evaluate`) lists every option.

### 5. Read the results

A run ends with

```
Done: 20 attempts, 21 programs kept.
  Best score 0.4120: runs/my_condition/run/candidates/script_014.py
  Model use this session: 24 calls, ... input + ... output tokens, ... min waiting on the model.
  Run total in runs/my_condition/run/usage.json; multiply by your provider's prices for the cost.
Sample from it:    simauthor generate runs/my_condition -n 100
Keep improving it: simauthor run --resume runs/my_condition --iterations 50
```

The best program is a standalone Python file: read it, edit it, or run it.

```
runs/my_condition/
  initialization/
    scientific_blueprint.md       the model's notes on the condition
    script_000.py                 the first program, S(0)
  run/
    candidates/script_NNN.py      every program, exactly as it ran
    tree.json                     score, report, parent and visits of each program
    mechanism_library.json        edits that helped, as named mechanisms (once one has)
    generated/                    the latest program's recordings
    visual/node_NNN.png           the comparison figure the model saw
    logs/                         every prompt and reply
    run_config.json, run_stats.json, usage.json
```

Scores are in [0, 1] but their scale depends on the evaluator and the data.
`simauthor check` prints the score of real recordings against each other, which
is roughly the best a simulator can reach on that data.

### 6. Generate recordings

```bash
simauthor generate runs/my_condition -n 10 --out samples/my_condition
```

This runs the best program of the run and writes 10 new recordings to
`samples/my_condition/` (by default `samples/<name>/`; the folder must be new
or empty). Give it a `.py` file instead of a run folder to use any single
program, for example one you edited.

### 7. Keep improving

```bash
simauthor run --resume runs/my_condition --iterations 50
```

This continues the same run, with its settings, up to 50 attempts in total.
In the paper's 18 runs, the median run had made 77% of its final improvement by
attempt 20 and 97% by attempt 50, though a few runs kept improving late.
Long stretches without a better program are normal: in the aortic stenosis
example, attempts 1 to 19 all scored below the first program.

## Your own signal or evaluator

The evaluator is the most important choice you make. It is the only thing the
search optimizes: the model will chase whatever it measures and will not fix
what it misses. It decides what "close to real" means for your signal and your
question.

**What an evaluator produces.** For a folder of generated recordings it returns
two things, as a `simauthor.Feedback`:

- a **score** in [0, 1], higher is closer to the real recordings. The search
  uses it to choose which program to revise next;
- a **report**, a short markdown text of what differs and by how much. The
  model reads it when it edits the program, so it decides *how* the program
  changes.

Optionally it also draws a **figure** of real and generated examples for models
that accept images. It declares the **output format** the simulator must write
(file type, channels, sampling rate, duration), and it raises `InvalidOutput`
when generated files cannot be judged; such a program is discarded and the
search continues.

**Examples in this repository.**

| Evaluator | Signal | How it compares | Where |
|---|---|---|---|
| `audio` (built in) | heart and lung sounds, `.wav` | histogram overlap of 13 MFCCs and the zero-crossing rate | [`simauthor/evaluators/audio.py`](simauthor/evaluators/audio.py) |
| PPG (paper) | photoplethysmography | similarity of pulse-level statistics: pulse intervals, amplitudes, waveform shape | [`paper/evaluators/signal/ppg/morphology.py`](paper/evaluators/signal/ppg/morphology.py) |
| ECG (paper) | two-lead ECG | energy distance between embeddings of a frozen ECG encoder (ECGFounder) | [`paper/evaluators/representation/ecg/ecg_founder.py`](paper/evaluators/representation/ecg/ecg_founder.py) |

The two paper evaluators are kept as they ran for the paper; they are examples
to read and adapt into a `simauthor.Evaluator`, not files to pass to `--evaluator`.

**Many ways to measure the same thing.** Even "the distributions match" can be
measured in many ways, and each one rewards something different:

- hand-crafted features: spectral (MFCC, band power), temporal (zero-crossing
  rate, envelope), morphological (interval lengths, wave amplitudes);
- embeddings from a pretrained encoder (ECGFounder, PaPaGei, audio models),
  which capture what the encoder learned to notice;
- a distance between the two sets: histogram overlap, energy distance, MMD, a
  classifier that tries to tell real from generated;
- a check on variety, so that a program writing the same record a hundred times
  cannot score well.

**Beyond distribution match.** You can also add what you know, such as rules
("the murmur lies between S1 and S2") or clinical features. Fold them into the
score, and name in the report the check that failed.

**A useful report** is specific and directional ("heart-rate variability is too
low: standard deviation 2 bpm, real 8 bpm"), lists the largest differences
first, and says what already matches, so the model does not break it.

```bash
cp simauthor/evaluators/template.py my_evaluator.py      # subclass simauthor.Evaluator, then edit
simauthor check --ref my_data/ --evaluator my_evaluator.py      # real vs real should score high, real vs a sine low
simauthor evaluate --ref my_data/ --gen some_recordings/ --evaluator my_evaluator.py   # score any folder against the reference
simauthor run --condition "..." --ref my_data/ --evaluator my_evaluator.py --out runs/mine --quick
```

[`simauthor/evaluators/README.md`](simauthor/evaluators) walks through the
interface with the template.

## The mechanism library

The search tree remembers programs; the mechanism library remembers what made
them better. When an edit raises the score by at least 0.02 (`--min-delta`), a
short extra model call compares the program before and after, and names the
change: a name, one sentence, and the key line of code. The entry from attempt
24 of the [aortic stenosis example](#example-aortic-stenosis-start-to-finish):

```json
{
  "name": "add_baseline_wander_component",
  "mechanism": "Introduces a very low-frequency baseline wander component generated from filtered white noise to simulate sensor movement and reduce unrealistic zero-crossing rates.",
  "code_snippet": "sos_wander = signal.butter(2, 5, btype='lowpass', fs=fs, output='sos')",
  "source_node": 24,
  "delta": 0.21247
}
```

Every later revision prompt lists the eight most recent mechanisms, and the
model decides whether one fits the program it is editing. This lets a change
found on one branch of the tree reach the others. A mechanism found again is
counted rather than repeated, and the score gain is stored but never shown to
the model. In the paper, removing the library lowered the final score less
than removing the report did, but slowed the search on all six tasks.

The library is saved as `runs/<name>/run/mechanism_library.json`. Read it for
a short account of what mattered in a run.

## Safety

SimAuthor runs the programs the model writes on your machine, as ordinary
Python processes with your user rights. Each runs in its own output folder,
without environment variables whose names contain KEY, TOKEN, SECRET, PASSWORD
or CREDENTIAL, and is stopped after 10 minutes. That is not a sandbox: use a
container or VM if that matters to you.

## Limits

- The score measures how close the generated recordings are to real ones as a
  distribution. It does not show that the simulator is physiologically right.
  Nothing here is for diagnostic or clinical use.
- The LLM can learn to please the evaluator, as in the
  [aortic stenosis example](#example-aortic-stenosis-start-to-finish), where a
  baseline wander was added to lower the zero-crossing rate.
- On COPD lung sounds, all three final programs replaced the physical crackle
  model with band-passed noise, and the samples lose the breathing cycle. On
  COVID-19 coughs the method failed (paper, appendix M).
- All six tasks are biomedical signals. Other domains have not been tested.

## The paper

On six biomedical tasks (heart and lung sounds, PPG, ECG), SimAuthor
outperforms score-only search on all six at a budget of 100 attempts, and its
gains hold on held-out recordings. [`paper/`](paper) holds everything behind the paper: all 18 main runs with
every program they wrote, the simulators for all six tasks
([`paper/simulators/`](paper/simulators)), the ECG and PPG evaluators, the
baselines, ablations and revision audit.

No recordings are redistributed. The tasks use public research datasets under
their original licences: ZCHSound (VSD), BMD-HS (AS), ICBHI 2017 and KAUH
(COPD), MIMIC PERform AF and a long-term AF PPG set (AF), PTB-XL and
Chapman–Shaoxing–Ningbo (LQT, WPW). Recording counts and splits are listed in
the paper's appendix.

## Going further

**Build your own harness on SimAuthor.** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
maps each part of the method to the file that implements it, and says what to
change for a different selection rule, different prompts or a different memory.

**Call it from Python.** `author()` runs the same authoring as `simauthor run`. A run started this way
is continued by calling `author()` again with the same arguments, not with `--resume`, and its
token use is in `client.usage` rather than `usage.json`:

```python
from simauthor import author, load_evaluator, create_client

result = author("runs/my_condition", "Mitral regurgitation", "data/my_condition",
                evaluator=load_evaluator("audio"), client=create_client("gemini-3.1-pro-preview"),
                attempts=20)
print(result["best_score"], result["best_script"])
```

**Start from a simulator you already have.** Copy it to
`runs/<name>/initialization/script_000.py` before `simauthor run`, and it is
used as the first program instead of one the model writes. It must follow the
evaluator's output format (top-level `OUTPUT_DIR` and `N_SAMPLES` constants,
files in the stated format). This was not evaluated in the paper.

**Give the model your own notes.** Write what you know about the condition in
a markdown file and pass `--blueprint notes.md`; it replaces the notes the
model writes and is shown to the model at every edit.

**Run the tests.** `pytest` runs the offline tests in under a minute, with no
key. Use it after changing the code.

## Repository layout

```
simauthor/            the method, about 1,400 lines (tour: docs/ARCHITECTURE.md)
  cli.py                the simauthor command
  author.py             the loop: select, revise, run, score, keep
  initialize.py         scientific blueprint and first program
  tree.py               which program to revise next (flat PUCT)
  library.py            named mechanisms
  evaluator.py          the evaluator interface
  llm.py                Gemini, OpenAI-compatible (DeepSeek, ...), mock
  runner.py             running model-written programs
  prompts/              all prompt templates
  evaluators/           the built-in audio evaluator, a template and a guide
paper/                everything behind the paper
tests/                offline tests (pytest)
docs/                 project page and code tour
```

## License and citation

MIT License: see [LICENSE](LICENSE). If you use SimAuthor, please cite the
paper ([CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{wang2027simauthor,
  title     = {{SimAuthor}: Harnessing Foundation Models for Persistent Scientific Simulator Authoring},
  author    = {Wang, Yishan and Piao, Ran and Funk, Mathias and Saeed, Aaqib},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=qxPLi2aZH7}
}
```
