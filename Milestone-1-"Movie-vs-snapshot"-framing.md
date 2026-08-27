Build the First PULSE “Movie vs Snapshot” Experiment

We now have a working baseline PULSE installation on Apple Silicon, with MPS support, synthetic training, missing-modality reconstruction, and access to the ordered 16-dimensional Visit-State sequence.

The next goal is to test a specific hypothesis:

A temporally ordered longitudinal representation contains information that is not recoverable from the same observations treated as unordered snapshots.

Do not add FHIR yet. Do not change the core PULSE architecture unless absolutely necessary. Build this experiment around the existing code so that upstream PULSE remains a clean baseline.

1. Create a synthetic dynamical-patient generator

Add a new generator separate from the existing PULSE synthetic generator.

Each simulated patient should have an underlying hidden physiological state:

S_t

that evolves through time according to a known dynamical process.

Start simple. Use a low-dimensional hidden state, perhaps 3–5 dimensions, and generate 20 visits per patient.

Use roughly 2,000–5,000 patients initially.

The hidden dynamics should include several recognizable trajectory types, such as:

* stable
* gradual improvement
* gradual deterioration
* abrupt deterioration followed by recovery
* oscillation
* accelerating deterioration

These trajectory labels are for evaluation only. Do not provide them to PULSE during training.

Add modest process noise so patients are not identical.

Save the actual hidden state S_t as ground truth for later analysis.

2. Generate two observed modalities from the hidden state

Project the hidden physiological state into two higher-dimensional observed modalities compatible with ordinary PULSE.

For example:

* modality_a: 32 dimensions
* modality_b: 64 dimensions

Each modality should be generated using a different nonlinear projection of S_t, plus observation noise.

Conceptually:

S_t \rightarrow X^A_t

S_t \rightarrow X^B_t

Neither modality should trivially expose the original hidden state.

Include optional missingness, but keep the first experiment relatively clean. A missing rate around 10–20% is sufficient.

Preserve:

* patient ID
* visit number
* actual time
* hidden physiological state S_t
* trajectory type
* observed modality values

3. Train ordinary PULSE on the ordered trajectories

Train the existing PULSE model on these synthetic longitudinal observations.

Do not provide S_t or trajectory type to PULSE.

Use approximately:

* latent_dim=16
* hidden_dim=128
* 20 visits
* MPS device
* enough epochs to show stable convergence

Use a train / validation / test split by patient.

No patient should appear in more than one split.

Save the trained model and latent Visit-States.

4. Establish three experimental conditions

Create three representations of the same patient observations.

Condition A — Movie

Preserve the actual temporal order:

X_1 \rightarrow X_2 \rightarrow ... \rightarrow X_{20}

Run these through PULSE normally.

Condition B — Shuffled movie

Use exactly the same observations for each patient but randomly permute visits:

X_{7} \rightarrow X_{2} \rightarrow X_{15} \rightarrow ...

Do not regenerate the measurements.

The only thing changed must be temporal order.

Run the shuffled histories through the same trained PULSE model.

Use a fixed random seed and record the permutation.

Condition C — Snapshot

Use only the current visit when predicting the next visit.

The purpose is to create a baseline in which no longitudinal history is available.

If necessary, implement a lightweight baseline predictor rather than modifying PULSE.

Keep model capacity reasonably comparable and document any difference.

5. Primary prediction test

For each condition, use the representation available through time t to predict the observations at t+1.

Evaluate prediction separately for:

* modality A
* modality B
* both combined

Use appropriate reconstruction metrics such as:

* mean squared error
* mean absolute error
* explained variance or R^2, if appropriate

The primary comparison is:

Q_{\text{ordered}}

versus

Q_{\text{shuffled}}

versus

Q_{\text{snapshot}}

where Q is next-visit prediction quality.

Define a first simple “movie advantage” metric:

M_{\text{movie}}
=
Q_{\text{ordered}}
-
Q_{\text{shuffled}}

and also:

M_{\text{history}}
=
Q_{\text{ordered}}
-
Q_{\text{snapshot}}.

Report both.

6. Compare the learned latent state with the known hidden physiological state

Because this is synthetic data, we know the actual S_t.

Ask how much of the real underlying dynamical state can be recovered from PULSE’s 16-D Visit-State.

Do not require one-to-one correspondence between latent dimensions and hidden-state dimensions.

Use simple probes such as linear regression from:

Z_t \rightarrow S_t

on held-out patients.

Report prediction quality.

Also compare whether the ordered PULSE representation recovers S_t better than the shuffled representation.

7. Test whether latent motion contains additional information

For each patient calculate:

\Delta Z_t = Z_t - Z_{t-1}

and, because actual elapsed time is known:

V_t =
\frac{Z_t-Z_{t-1}}{\Delta t}.

Call this latent velocity.

Then test whether:

[Z_t,V_t]

predicts S_{t+1} or X_{t+1} better than:

Z_t

alone.

This is an important test.

Two patients may occupy nearly the same latent position but be moving in different directions.

Measure whether direction adds predictive information beyond position.

8. Add a temporal reversal test

For selected test patients compare:

X_1,X_2,...,X_{20}

against:

X_{20},X_{19},...,X_1.

Again, the observations are identical.

Only temporal direction changes.

Measure:

* distance between resulting latent states
* next-state prediction quality
* whether inferred latent velocity reverses meaningfully

This is intended to test whether PULSE has learned direction rather than merely exposure to a set of observations.

9. Create simple visualizations

Use PCA as the primary visualization method.

Do not use t-SNE as the first-line visualization.

Produce:

Plot A

PCA projection of the 16-D PULSE Visit-State trajectories for perhaps 20 representative patients.

Connect visits in temporal order.

Plot B

The actual ground-truth hidden-state trajectories projected into 2-D if necessary.

Plot C

Ordered versus shuffled latent trajectories for the same patients.

Plot D

Prediction error:

* ordered
* shuffled
* snapshot

Plot E

Prediction using:

* Z_t
* [Z_t,V_t]

Use matplotlib and save figures to an outputs/ or results/ directory.

10. Do not implement transfer entropy yet

We eventually want to test quantities such as:

I(Z_{\text{past}};Z_{\text{future}}\mid Z_t)

and transfer entropy.

Do not add information-theoretic estimators in this first experiment.

First establish that:

1. temporal order matters,
2. PULSE recovers part of the underlying dynamical state,
3. latent velocity contains useful information.

If those fail, transfer-entropy results will be difficult to interpret.

11. Statistical evaluation

Use held-out patients.

For ordered-versus-shuffled comparisons, keep the same patient samples paired.

Report:

* mean metric
* standard deviation
* paired difference
* confidence interval if convenient

A simple bootstrap confidence interval across patients is sufficient.

Do not overcomplicate statistical analysis yet.

12. Suggested file structure

Keep experimental work outside the existing PULSE package where practical.

For example:

experiments/
    movie_vs_snapshot/
        generate_dynamic_data.py
        train_dynamic_pulse.py
        evaluate_movie.py
        analyze_latent_motion.py
        plot_results.py
        README.md
results/
    movie_vs_snapshot/

Reuse existing PULSE public APIs.

Avoid modifying files under pulse/.

13. Reproducibility

Set random seeds for:

* Python
* NumPy
* PyTorch
* trajectory generation
* temporal permutations

Record experiment configuration in JSON or YAML alongside results.

Include exact commands in the experiment README.

14. Initial scale

Do not optimize for maximum dataset size.

Start with a configuration small enough to iterate quickly:

* 2,000 patients
* 20 visits
* hidden state dimension: 4
* modality A: 32
* modality B: 64
* PULSE latent state: 16
* MPS
* approximately 20–50 training epochs

Increase scale only if necessary.

15. Final report

At completion, summarize:

1. Did ordered history predict the future better than shuffled history?
2. Did ordered history outperform snapshot-only prediction?
3. How large was the movie advantage?
4. Could PULSE’s latent state recover the actual hidden physiological state?
5. Did latent velocity improve prediction beyond latent position?
6. What happened when trajectories were reversed?
7. Do PCA trajectories look coherent or mostly like unstructured clouds?
8. Were any PULSE source-code modifications required?
9. What should be the next experiment?

Also provide the exact commands needed to reproduce the entire experiment.

Do not begin FHIR integration or transfer-entropy analysis until this baseline Movie-vs-Snapshot experiment is complete.

The central result I’d watch first is not even the PCA plot. It is whether the same observations, in the correct order, predict the future better than those observations in shuffled order. If that survives a clean held-out test, we have our first empirical foothold for “movie information.”