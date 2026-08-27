this repo is an install of the PULSE software mentioned in https://github.com/ww20hust/LongitudinalGeneration as described in https://www.nature.com/articles/s43588-026-01026-5

"Multimodal models capable of imputing diverse data used in single-cell biology studies provide potential foundational opportunities in clinical practice. However, patient data uniquely comprise longitudinal mosaic measurements that reflect underlying physiological dynamics and exhibit temporal covariation, demanding a specialized approach. Here we present Patient Unified Longitudinal Signal Engine (PULSE), a longitudinal self-supervised framework that explicitly encodes personalized past states (historical paired modalities) to reconstruct full profiles from subsequent unpaired measurements, thus enhancing current visit multimodal alignment and generation. Applied to the UK Biobank, PULSE accurately generates metabolomic profiles and proteomic profiles from sparse routine blood tests."

I (Tom Munnecke) have been dealing with electronic representation of the medical record since the 1970s.   I was a member of the MUMPS Development Committee, and used the MUMPS language to develop the VA VistA Electronic Medical Record System (Originally called the Decentralized Hospital Computer Program (DHCP). I (and a group called the VA Hardhats) designed the software around the notion of a kernel which contained a metadata-driven approach called FileMan, mapping the semantics of all of the 100,000+ data elements.  Open Source wasn't think at that time, but we wanted our software to be publicly availble, which we called "public domain." I helped port the VA system to the Department of Defense Composite Health Care System (CHCS), installed at 750 medical record systems world wide.  This software was ported to the Indian Health Care RPMS system, as well as adopted in various national health services, including Finland.

Looking back at over 5 decades of this approach, and seeing Epic's implementation of this technology now as a patient, I am amazed at the durability of this code, even with current efforts to 

A graduate student (later to become founder and CEO of Epic Systems) named Judy Faulkner took a similar technical approach in a very proprietary approach, which is now the Epic medical record system.

## Baseline setup log — 2026-08-27 (Mac Mini, Apple Silicon, 64 GB)

Goal for this pass: a clean, reproducible install and a working synthetic
example, with **no** FHIR integration and **no** model changes yet. Full
detail lives in [`LOCAL_SETUP.md`](https://github.com/munnecke/PULSE/blob/main/LOCAL_SETUP.md)
in the repo; this is the short version.

**Environment**

- Repo cloned to `/Users/munnecke/github/PULSE`.
- Two Pythons are present on this Mac: `pyenv`'s `python3.12.5` turned out to
  be an **x86_64** build (Rosetta), which silently produces a `torch` wheel
  with no MPS support. The correct choice is Homebrew's arm64-native
  `python3.13` (`/opt/homebrew/bin/python3.13`).
- Virtual environment: `.venv` at the repo root, created from that arm64
  Python. System Python untouched.

**Install**

```bash
/opt/homebrew/bin/python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` only lists `torch`, `numpy`, `tqdm`, but `pulse/__init__.py`
eagerly imports `pulse.clinical_benchmark`, which needs `pandas` and
`scikit-learn`. Installed both manually; worth fixing upstream in
`requirements.txt` at some point.

**PyTorch / MPS**

- torch `2.13.0`, arch `arm64`
- `torch.backends.mps.is_built()` → `True`
- `torch.backends.mps.is_available()` → `True`
- Ran the model on `device="mps"` with **no code changes and no unsupported
  operators** — GRUCell, LayerNorm, and the linear encoder/decoder stacks are
  all covered by the MPS backend at this torch version.

**Verification performed**

1. Minimal import test (`torch`, `pulse`, `LongitudinalDataset`,
   `create_synthetic_data`, `PulseModel`, `Trainer`) — all pass.
2. CPU smoke test (100 patients, 3 visits, 2 modalities, `latent_dim=16`,
   `hidden_dim=32`, 3 epochs) — forward, loss, backward, and checkpointing
   all verified; loss fell 3.57 → 3.04 → 2.81.
3. Same smoke test on `mps` — loss fell 3.64 → 3.08 → 2.85, tracking CPU
   closely. No architecture changes needed for MPS.
4. Standard README-style run via `scripts/train.py` on `mps`, 20 epochs —
   `total_loss` fell from 2.25 to 2.05 and plateaued, `kl_loss` and
   `alignment_loss` decayed smoothly toward 0 under KL annealing. Sensible
   convergence, no divergence/NaNs.
5. Missing-modality imputation via `scripts/inference.py` and
   `model.impute_missing(...)` — confirmed the model generates real, finite
   values for a deliberately-missing modality at visit 2 of a 3-visit
   sequence.

**Where the latent states live (mapped, not yet modified)**

- Modality latents (mu, logvar): `pulse/core/encoders.py`, called from
  `PulseModel.encode_visit()` in `pulse/model.py` — shape `(batch, latent_dim)`.
- Historical / Past-State: raw hidden state from the temporal module
  (`pulse/core/temporal.py`), encoded by `PastStateEncoder`
  (`pulse/core/encoders.py`) — shape `(batch, latent_dim)`.
- Fused Visit-State `Z^N`: `compute_visit_state_dynamic()` in
  `pulse/core/fusion.py` — shape `(batch, latent_dim)`.
- Sequence of Visit-States across visits: accumulated in
  `PulseModel.forward()`, returned as `output["visit_states"]` when called
  with `return_all_visit_states=True` — already exposed by the model, no
  change needed.

**New files added locally (upstream `pulse/` untouched)**

- `scripts/smoke_test.py` — the tiny forward/loss/backward/checkpoint test
  described above, runnable on `cpu` or `mps`.
- `scripts/inspect_latent_trajectory.py` — loads a checkpoint, runs several
  synthetic patients through the model, and writes the per-visit 16-D
  Visit-State to CSV (`patient_id, visit_number, z1..z16`), using the
  model's existing `return_all_visit_states=True` output.
- `LOCAL_SETUP.md` — full setup log with exact commands.

Local changes are committed separately from upstream history
(`Add local Apple Silicon setup and latent trajectory inspection`), so the
upstream commit history from `ww20hust/LongitudinalGeneration` stays intact.
`origin` now points at `munnecke/PULSE`; `upstream` points at the original
`ww20hust/LongitudinalGeneration`.

Not done yet, intentionally: no FHIR integration, no external/clinical
datasets (MIMIC, UK Biobank, etc.), no performance optimization, no
redesign of the latent representations above.

