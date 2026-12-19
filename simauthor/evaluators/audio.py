"""Built-in audio evaluator (`--evaluator audio`): MFCC and zero-crossing-rate distributions.

Each of 14 features is compared as a histogram overlap with the reference set;
the score is their mean. Copy this file to start your own evaluator.
"""

import numpy as np

from simauthor.evaluator import Evaluator, Feedback, InvalidOutput

SR = 16000
N_MFCC = 13


class MFCCEvaluator(Evaluator):
    name = "mfcc"
    signal = "audio"
    file_ext = ".wav"
    # The output contract given to the model (the paper's audio specification).
    contract = """### Output Format
- File format: WAV
- Channels: mono
- Synthesize internally at 44100 Hz, then resample to 16000 Hz before saving
- Duration per sample: 10.0 seconds
- Number of samples: generate exactly {num_samples} diverse samples
- Normalization: peak-normalize to prevent clipping
- Use `scipy.io.wavfile` or `soundfile` to write output files

### Output Directory and Naming
- Save samples to: `{output_dir}/`
- Create the output directory if it does not exist
- Filename: include the condition abbreviation and sample index"""
    # What the scientific blueprint should describe for audio.
    knowledge = """The Blueprint must describe the following audio-specific properties:

- acoustic event structure (heart sounds, murmurs, lung sounds, etc.);
- temporal organization and timing patterns;
- spectral characteristics and dominant frequency bands;
- frequency ranges and amplitude relationships between components;
- envelope or amplitude-modulation behavior;
- recording or acquisition variability;
- modality-specific discriminative features that distinguish this condition from confusable conditions in the audio domain."""

    # ── features ──────────────────────────────────────────────────────────

    def __init__(self):
        self._cache = {}     # reference features, keyed by the folder's file names, sizes and times

    def _features(self, folder: str):
        files = self.files(folder)
        key = (str(folder), tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files))
        if key not in self._cache:
            self._cache = {key: self._extract(files)}      # keep one folder: the reference
        return self._cache[key]

    def _extract(self, files):
        try:
            import librosa
        except ImportError:
            raise SystemExit('The audio evaluator needs librosa: pip install "simauthor[audio]"')
        feats, failed = [], 0
        for f in files:
            try:
                y, _ = librosa.load(str(f), sr=SR)
                if not np.all(np.isfinite(y)) or len(y) < 2048:
                    raise ValueError("non-finite or too short")
                y = y / (np.max(np.abs(y)) + 1e-8)
                mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
                zcr = librosa.feature.zero_crossing_rate(y)
                v = np.concatenate([mfcc.mean(axis=1), [zcr.mean()]])
                if np.all(np.isfinite(v)):
                    feats.append(v)
                else:
                    failed += 1
            except Exception:
                failed += 1
        return (np.array(feats) if feats else np.empty((0, N_MFCC + 1))), failed

    @staticmethod
    def _overlap(a, b, n_bins=30) -> float:
        lo, hi = min(a.min(), b.min()) - 0.5, max(a.max(), b.max()) + 0.5
        bins = np.linspace(lo, hi, n_bins)
        ha, _ = np.histogram(a, bins=bins, density=True)
        hb, _ = np.histogram(b, bins=bins, density=True)
        return float(np.clip(np.sum(np.minimum(ha, hb)) * (bins[1] - bins[0]), 0.0, 1.0))

    # ── score + report ───────────────────────────────────────────────────

    def analyze(self, reference_dir: str, generated_dir: str) -> Feedback:
        real, real_failed = self._features(reference_dir)
        gen, gen_failed = self._extract(self.files(generated_dir))
        meta = {"n_reference": len(real), "n_valid_generated": len(gen)}
        if len(real) < 3:
            raise ValueError(f"{reference_dir}: only {len(real)} readable .wav recordings; at least 3 are needed.")
        if len(gen) < 3:
            raise InvalidOutput(f"only {len(gen)} of the generated recordings could be read")

        mean, std = real.mean(axis=0), real.std(axis=0) + 1e-8
        rz, gz = (real - mean) / std, (gen - mean) / std
        overlaps = [self._overlap(rz[:, i], gz[:, i]) for i in range(rz.shape[1])]
        score = float(np.mean(overlaps))

        names = [f"MFCC-{i}" for i in range(N_MFCC)] + ["ZCR"]
        rows = ["| Feature | Overlap | Mean shift | Spread ratio | Status |", "|---|---|---|---|---|"]
        under = over = 0
        for i, name in enumerate(names):
            shift = gz[:, i].mean() - rz[:, i].mean()
            ratio = gz[:, i].std() / (rz[:, i].std() + 1e-8)
            status = "under" if ratio < 0.5 else "over" if ratio > 2.0 else "—"
            under += status == "under"
            over += status == "over"
            rows.append(f"| {name} | {overlaps[i]:.4f} | {shift:+.3f} σ | {ratio:.3f} | {status} |")
        worst = int(np.argmin(overlaps))
        notes = [f"Reference: {len(real)} valid" + (f" ({real_failed} failed)" if real_failed else ""),
                 f"Generated: {len(gen)} valid" + (f" ({gen_failed} failed)" if gen_failed else ""),
                 f"Worst overlap: {names[worst]} (overlap = {overlaps[worst]:.3f})."]
        if under or over:
            notes.append(", ".join(s for s in (f"{under} under-diverse" if under else "",
                                               f"{over} over-diverse" if over else "") if s)
                         + " (outside 0.5×–2.0× range).")
        else:
            notes.append("All features within 0.5×–2.0× diversity range.")
        report = ("## Audio Signal-Space Discrepancy Report (MFCC + ZCR)\n\n"
                  f"Reference (empirical sample): {len(real)} files  |  Generated: {len(gen)} files  |  "
                  f"SR: {SR} Hz  |  MFCCs: {N_MFCC}  |  ZCR in score: yes\n"
                  f"Overall overlap score: {score:.4f}  (1.0 = identical distributions)\n\n"
                  "Per-recording peak-normalisation is applied; MFCC-0 reflects spectral shape after "
                  "amplitude removal, not absolute loudness.\n\n"
                  + "\n".join(rows) + "\n\n### Observations\n" + "\n".join(f"- {n}" for n in notes))
        meta["per_feature_overlap"] = overlaps
        return Feedback(score, report, f"MFCC+ZCR overlap {score:.3f}; worst {names[worst]}", meta)

    # ── figure for the model ─────────────────────────────────────────────

    def figure(self, reference_dir: str, generated_dir: str, png_path: str, seed: int) -> bool:
        """Mel spectrograms of 3 real (top) and 3 generated (bottom) recordings, 20 Hz–2 kHz."""
        import librosa
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rng = np.random.default_rng(seed)
        pick = lambda fs: [fs[i] for i in sorted(rng.choice(len(fs), size=min(3, len(fs)), replace=False))]
        real, gen = pick(self.files(reference_dir)), pick(self.files(generated_dir))
        if not real or not gen:
            return False

        def mel_db(p):
            y, _ = librosa.load(str(p), sr=SR)
            m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=512, n_mels=128, fmin=20, fmax=2000)
            return librosa.power_to_db(m, ref=np.max)

        dbs = [[mel_db(p) for p in real], [mel_db(p) for p in gen]]
        vmin = min(d.min() for row in dbs for d in row)
        vmax = max(d.max() for row in dbs for d in row)
        n = max(len(real), len(gen))
        fig, axes = plt.subplots(2, n, figsize=(3 * n, 5), squeeze=False)
        for r, (row, label) in enumerate(zip(dbs, ("Real", "Generated"))):
            for c in range(n):
                ax = axes[r, c]
                ax.set_xticks([]); ax.set_yticks([])
                if c < len(row):
                    ax.imshow(row[c], aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax,
                              extent=[0, row[c].shape[1] * 512 / SR, 0, 2.0])
                if c == 0:
                    ax.set_ylabel(f"{label}\n(kHz)", fontsize=9)
        fig.suptitle("Real (top) vs Generated (bottom) — mel-spectrograms", fontsize=11, y=1.02)
        plt.tight_layout()
        fig.savefig(png_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return True
