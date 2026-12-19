"""Template evaluator for your own task.

An evaluator compares a folder of real recordings with a folder of simulator
outputs and returns two things:

  * score  -- a number in [0, 1]; the search uses it to decide what to revise
  * report -- markdown text; the refiner reads it to decide *how* to revise

This example computes a few per-record audio features with NumPy/SciPy and
scores how close the generated feature distributions are to the real ones:
both where they are centred and how widely they spread.
Replace FEATURES with whatever matters for your signal.

The output contract (what the simulator must write) is inherited from the
built-in audio evaluator: 100 mono WAV files, 10 s at 16 kHz.

Use it with:
  simauthor check --ref data/my_ref --evaluator my_evaluator.py
  simauthor run --condition "..." --ref data/my_ref --evaluator my_evaluator.py --out runs/my_task

Copy it first: python -c "import simauthor.evaluators as e, shutil; shutil.copy(e.__path__[0] + '/template.py', 'my_evaluator.py')"
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from simauthor import Feedback, InvalidOutput
from simauthor.evaluators.audio import MFCCEvaluator

SR = 16000  # analysis rate


def load(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    return x / (np.max(np.abs(x)) + 1e-9)


def rms_envelope(x, win=0.05):
    n = int(win * SR)
    frames = x[: len(x) // n * n].reshape(-1, n)
    return np.sqrt((frames ** 2).mean(axis=1))


FEATURES = {
    # name: function(record) -> float
    "RMS level": lambda x: float(np.sqrt(np.mean(x ** 2))),
    "Envelope variability": lambda x: float(np.std(rms_envelope(x)) / (np.mean(rms_envelope(x)) + 1e-9)),
    "Spectral centroid (Hz)": lambda x: float(
        np.sum(np.fft.rfftfreq(len(x), 1 / SR) * np.abs(np.fft.rfft(x))) / (np.sum(np.abs(np.fft.rfft(x))) + 1e-9)),
    "Zero-crossing rate": lambda x: float(np.mean(np.abs(np.diff(np.sign(x))) > 0)),
}


class MyEvaluator(MFCCEvaluator):       # reuse the audio contract (and its figure); replace analyze()
    name = "my_evaluator"                # recorded in tree.json

    def features(self, folder):
        rows = []
        for p in self.files(folder):
            try:
                rows.append([f(load(p)) for f in FEATURES.values()])
            except Exception:
                pass                                        # an unreadable file is simply not counted
        return np.array(rows)

    def analyze(self, reference_dir, generated_dir):
        real, gen = self.features(reference_dir), self.features(generated_dir)
        if len(gen) < 3:
            raise InvalidOutput(f"only {len(gen)} generated records could be read")
        # Compare both the centre and the spread of each feature: a simulator whose
        # outputs are all the same must not score well just because its mean is right.
        mu_r, mu_g, sd_r, sd_g = real.mean(0), gen.mean(0), real.std(0) + 1e-9, gen.std(0) + 1e-9
        centre = np.exp(-np.abs(mu_g - mu_r) / sd_r)        # 1 = same mean (in reference standard deviations)
        spread = np.exp(-np.abs(np.log(sd_g / sd_r)))       # 1 = same spread; 0.5 = twice or half as wide
        similarity = (centre + spread) / 2
        score = float(similarity.mean())

        rows = "\n".join(
            f"| {name} | {mr:.4g} ± {sr:.2g} | {mg:.4g} ± {sg:.2g} | {(mg - mr) / sr:+.2f} σ | {sg / sr:.2f}× | {q:.3f} |"
            for name, mr, mg, sr, sg, q in zip(FEATURES, mu_r, mu_g, sd_r, sd_g, similarity))
        report = (f"## Discrepancy report\n\nReference: {len(real)} files | Generated: {len(gen)} files\n"
                  f"Overall score: {score:.4f}\n\n"
                  "| Feature | Reference mean ± sd | Generated mean ± sd | Shift | Spread ratio | Similarity |\n"
                  "|---|---|---|---|---|---|\n" + rows +
                  "\n\nShift is in reference standard deviations; a spread ratio below 1 means the generated "
                  "records vary less than the real ones.")
        return Feedback(score, report, f"score {score:.3f}", {"n_valid_generated": len(gen)})
