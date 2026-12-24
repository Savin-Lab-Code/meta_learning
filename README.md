# meta_learning

Online hyperparameter optimization (OHO) in JAX. A network trains as usual, and while it trains, its learning rate, weight decay or KL weight is updated by gradient descent on a validation loss. The gradient comes from RTRL applied to the training loop itself ([Im, Savin and Cho, 2021](https://arxiv.org/abs/2102.07813)).

Everything about an experiment is one Python object, a `GodConfig` in `src/configs.py`: the network, the data, the optimizers, which hyperparameters are learned, and how their gradient is computed. To run something new, you write a config and don't touch the library.

The results, what was tried, what failed and what is planned are in **[docs/oho_writeup.pdf](docs/oho_writeup.pdf)**. This README is only about the code.

- [Which branch](#which-branch)
- [Install](#install)
- [First run](#first-run)
- [How a config is set up](#how-a-config-is-set-up)
- [Making your own experiment](#making-your-own-experiment)
- [Which config to start from](#which-config-to-start-from)
- [Reading the results](#reading-the-results)
- [Running on the cluster](#running-on-the-cluster)
- [How the code is laid out](#how-the-code-is-laid-out)
- [Tests](#tests)
- [Known problems](#known-problems)

## Which branch

| Branch | What it is |
|---|---|
| `master` | The version to run experiments with. This README describes it. |
| `paralens_rewrite` | A rewrite in progress. It replaces the separate code paths for inference, learning and meta-learning with one composable building block (parametric lenses), so that a new learning rule or optimizer no longer needs edits in five files. Its configs look different from the ones here. Section 6 of the writeup describes the design and what is still missing. |
| commit `607f82b` | The code that produced the RNN and GRU results in the writeup (December 2025). Its config format is older and does not match this README. |

The other branches are old experiments.

## Install

### With Docker

The image `thewillyp/devenv:1.0.94-cpu` contains Python 3.13 and every package this code needs. Start it from the top of the repository:

```bash
git clone https://github.com/Savin-Lab-Code/meta_learning
cd meta_learning
docker run --rm -it -v "$PWD":/workspace/meta_learning -w /workspace/meta_learning thewillyp/devenv:1.0.94-cpu bash
```

On an NVIDIA GPU use the `gpu` image:

```bash
docker run --rm -it --gpus all -v "$PWD":/workspace/meta_learning -w /workspace/meta_learning thewillyp/devenv:1.0.94-gpu bash
```

On a cluster with Singularity or Apptainer:

```bash
singularity exec docker://thewillyp/devenv:1.0.94-cpu bash
singularity exec --nv docker://thewillyp/devenv:1.0.94-gpu bash
```

Use the numbered tags. The plain `cpu` and `gpu` tags are replaced with every new build and may no longer match this code.

Inside the container, go on with [First run](#first-run). Files written to `/tmp` in a Docker container are gone when it stops, so for a real run set `data_root_dir` and `log_dir` to a folder under `/workspace/meta_learning`.

### Without Docker

Python 3.13 is required (the code uses `copy.replace`). `src/pyproject.toml` does not list the dependencies, so install them directly:

```bash
git clone https://github.com/Savin-Lab-Code/meta_learning
cd meta_learning
python3.13 -m venv .venv && source .venv/bin/activate

pip install "jax==0.10.0" "matfree==0.3.0" \
    equinox optax pyrsistent cattrs toolz toposort jaxtyping \
    torch torchvision numpy scipy scikit-learn umap-learn matplotlib h5py clearml pytest
```

On an NVIDIA GPU use `"jax[cuda12]==0.10.0"`.

Two of the versions matter:

- **`jax==0.10.0`.** From 0.10.1 on, stacking thousands of arrays at once became very slow, and the data loader does that at startup. A run on MNIST then sits for many minutes before the first step.
- **`matfree==0.3.0`.** The Lanczos code breaks on 0.6.3.

`clearml` has to be installed even for local runs, because `configs.py` imports it. It does not need to be configured unless you use the cluster workflow.

## First run

This trains a 32-unit RNN on sequential MNIST for 200 steps while OHO learns its learning rate and weight decay. It takes about two minutes on two CPU cores, most of it compilation.

**1.** Add this to `src/configs.py`, above the `if __name__ == "__main__":` line:

```python
MY_FIRST_RUN = dataclasses.replace(
    OHO_RNN32_TEST,
    data_root_dir="/tmp/oho/datasets",
    log_dir="/tmp/oho/logs",
    sample_generators=[],
    levels=[
        dataclasses.replace(
            level,
            dataset=dataclasses.replace(level.dataset, num_examples_in_minibatch=50, num_examples_total=total),
        )
        for level, total in zip(OHO_RNN32_TEST.levels, [5_000, 1_000, 1_000])
    ],
)
```

**2.** In `src/main.py`, change `config = VAE_BETA_OHO` to

```python
    config = MY_FIRST_RUN
```

**3.** Run it from `src/`:

```bash
cd src
python main.py --cache-dir ~/.cache/jax_oho
```

MNIST downloads to `/tmp/oho/datasets` the first time. `--cache-dir` is where JAX keeps compiled programs, so a second run of the same config starts faster.

**4.** Look at what happened:

```bash
python - <<'PY'
import glob, os, sqlite3
db = sqlite3.connect(max(glob.glob("/tmp/oho/logs/metrics_*.sqlite"), key=os.path.getmtime))
for name in ["train/level0/loss/0/0/0", "train/level1/learning_rate/meta1_sgd1_lr/0/0/0/0"]:
    rows = db.execute("SELECT iteration, value FROM scalars WHERE series = ? ORDER BY iteration", (name,)).fetchall()
    print(name, rows[0], "->", rows[-1])
print("final test loss", db.execute("SELECT value FROM scalars WHERE series = 'eval_accumulated/level2/loss/0/0/0'").fetchone())
PY
```

## How a config is set up

The best example to read next to this section is `OHO_GRU128_CIFAR10` in `configs.py`.

### Levels

The main idea is `levels`, a list in which each level trains the one below it.

| Level | What it updates | What it uses | In a normal OHO run |
|---|---|---|---|
| 0 | the network weights | training loss | SGD on the training set |
| 1 | the hyperparameters of level 0 | validation loss | OHO |
| 2 | nothing | test loss | only measures |

One step of level 1 contains one or more steps of level 0, and one step of level 2 contains one or more steps of level 1. The test loss at level 2 is logged during training and never affects it.

### Top-level fields

| Field | What it does |
|---|---|
| `seed` | `global_seed` changes everything at once. `data_seed`, `parameter_seed` and `task_seed` change one source of randomness each. `sample_seed` is for the sample plots. |
| `clearml_run` | Whether to train. With `False` the program returns at once, which is how a template is registered on the cluster. `main.py` always sets it to `True`. |
| `data_root_dir`, `log_dir` | Where datasets and logs go. Most configs point to `/scratch/wlp9800/...`, so change these first. |
| `log_title` | A label stored with every metric. |
| `epochs` | Passes over the level 0 training set. |
| `checkpoint_every_n_minibatches` | How often metrics are logged (the name is misleading). |
| `checkpoint_every_n_epochs` | How often a checkpoint is saved. `0` is never. Only used on the cluster. |
| `nodes` | Every layer, by name. |
| `transition_graph` | The recurrent part, run once per time step. Each entry maps a layer to its inputs. Empty for feedforward networks. |
| `readout_graph` | Everything after it, up to the output. |
| `aliases` | Lets one layer appear in a graph under a second name, so the two share weights. |
| `hyperparameters` | Every learning rate, weight decay, momentum, time constant and KL weight, by name. |
| `levels` | The list above. |
| `sample_generators` | Plots made during training, such as VAE samples or the latent space. `[]` for none. |
| `label_mask_value`, `unlabeled_mask_value` | Values that mark padding in labels and in inputs. |
| `num_tasks` | Number of separate tasks trained in parallel. `1` in almost every config here. |

### The network

```python
transition_graph={"x": {}, "concat": {"x"}, "rnn1": {"concat"}},
readout_graph={"readout": {"rnn1"}},
nodes={
    "x": UnlabeledSource(),       # the input
    "concat": Concat(),           # flattens its inputs into one vector
    "rnn1": GRULayer(n=128, use_bias=True, use_random_init=False, time_constant="meta1_rnn1_time_constant"),
    "readout": NNLayer(n=10, activation_fn="identity", use_bias=True, init="lecun_normal"),
},
```

Names are yours to choose, and they are how everything else refers to a layer. Input sizes are worked out from the graph. All layer types are listed under `Node` in `meta_learn_lib/config.py`. For the VAEs, `make_vae_3conv(...)` and similar helpers at the top of `configs.py` build the nodes and graphs for you.

### Hyperparameters

```python
"meta1_sgd1_lr": HyperparameterConfig(
    value=0.001,                  # starting value
    kind="learning_rate",         # or weight_decay, momentum, time_constant, kl_regularizer_beta
    count=1,                      # more than 1 splits the optimizer's weights into that many blocks, each with its own value
    hyperparameter_parametrization=HyperparameterConfig.identity(),   # or softplus, squared, ...
    min_value=0.0,                # clipped to this range after every update
    max_value=jnp.inf,
    level=1,                      # the level that can learn it
    parametrizes_transition=True,
),
```

**A hyperparameter is fixed unless some optimizer lists it in `target`.** `level` is the level that would learn it, so the learning rate of the network has `level=1`, even though level 0 uses it. By convention its name starts with `meta1_`. The learning rate of OHO itself is `meta2_...` with `level=2`.

### One level

Each level is a `MetaConfig`.

| Field | What it does |
|---|---|
| `objective_fn` | The loss: `CrossEntropyObjective`, `RegressionObjective`, `BernoulliObjective` or `ELBOObjective`. |
| `dataset_source` | The dataset and how an image becomes a sequence. `CIFAR10TaskFamily(patch_h=1, patch_w=32, label_last_only=True)` reads one row per time step, with the label at the last one. |
| `dataset` | Batch size, number of examples, train or test split (`is_test`), augmentation and shuffling. |
| `validation.num_steps` | Time steps per update. Use the full sequence length for full BPTT, and `1` for feedforward networks. |
| `validation.reset_t` | Reset the recurrent state every this many time steps. Normally the sequence length. |
| `nested.num_steps` | Steps of the level below for each update of this one. `1` at level 1 updates the hyperparameters after every training step. |
| `nested.reset_t` | Restart everything below every this many steps. `None` never restarts, which is the online setting. |
| `track_influence_in` | See [the rule about inner optimizers](#if-the-inner-optimizer-has-memory). |
| `learner.model_learner` | How the gradient goes through the network's time steps. Normally `BPTTConfig(None)`. |
| `learner.optimizer_learner` | How the gradient goes through the training steps of the level below. **This is where OHO is chosen.** |
| `learner.optimizer` | Which optimizer updates which names. |
| `track_logs` | Extra diagnostics, such as the norm of the influence tensor. |
| `natural_gradient` | `None`, or `NaturalGradientConfig(damping=...)` to precondition the hyperparameter update. |

Two levels that use the same `dataset_source` and the same `is_test` draw from one pool without overlap. So 40,000 examples at level 0 and 10,000 at level 1 split the CIFAR10 training set into training and validation.

The steps in one epoch of level 0,

```
ceil(num_examples_total / num_examples_in_minibatch) * ceil(sequence length / validation.num_steps)
```

must be divisible by the product of `nested.num_steps` over all levels. If not, the run stops at the start with an error that shows both numbers.

### Choosing the learning rule

`optimizer_learner.method` at level 1 is one of these:

| Method | What it is |
|---|---|
| `RTRLConfig` | OHO as used in the writeup. Start here. |
| `TikhonovRTRLConfig`, `PadeRTRLConfig`, `MidpointRTRLConfig`, `HeunRTRLConfig`, `ImplicitEulerRTRLConfig` | Attempts to stabilize it. Each wraps an `RTRLConfig`. Section 3 of the writeup says how they did. |
| `UOROConfig`, `RFLOConfig` | Cheaper approximations. **They crash on this branch**, see [known problems](#known-problems). |
| `BPTTConfig` | Backpropagation through the last `nested.num_steps` training steps. |
| `IdentityLearnerConfig` | No gradient. This turns OHO off. |

Level 0 uses `ImmediateLearnerConfig`, because there is no training loop below it to differentiate through.

The fields of `RTRLConfig`:

| Field | What it does |
|---|---|
| `beta` | The rescaling called $\mu$ in the writeup. `1.0` is plain RTRL and `0.1` is what made the RNN runs stable. It has nothing to do with the $\beta$ of the VAE. |
| `damping` | Shrinks the influence tensor by this much each step. `0.0` is off. |
| `use_finite_hvp` | `None` for exact Hessian-vector products, or a step size such as `1e-3` for finite differences. |
| `unit_circle_clip` | `None`, `UnitCircleClip(...)`, which scales whole columns, or `SpectralClip(...)`, which finds the unstable directions with Lanczos and clips only those. |
| `start_at_step` | Keep the influence tensor at zero until this step. |
| `immediate_ema_decay` | Smooth the new contribution of each step with a moving average. `None` is off. |
| `propagation_clip` | Cap the norm of each column of the propagated influence tensor. `None` is off. |
| `influence_clip` | Only rescales columns while the Hessian product is computed, and undoes it after. It does not bound the influence tensor. |
| `lr_edge_margin` | Cap the learning rate at this fraction of the edge of stability. Needs `track_logs.largest_eigenvalue=True`. |

Setting `hessian_mode="gauss_newton"` in the level 0 `model_learner` replaces the Hessian with the Gauss-Newton matrix. It only works with `use_finite_hvp=None` at level 1.

### If the inner optimizer has memory

Momentum and Adam carry state from step to step, and the hyperparameters affect that state as well as the weights. The influence tensor has to include it, or the gradient is wrong and nothing warns you. To include it, add level 1 to `track_influence_in` of the **`nested`** field at level 0:

```python
track_influence_in=frozenset({0, 1})   # plain SGD only needs frozenset({0})
```

`OHO_RNN32_ADAM` is a complete example.

## Making your own experiment

Don't copy a whole config. Take the closest one and replace what differs with `dataclasses.replace`. The examples below can be pasted into `configs.py`.

```python
base = OHO_RNN32
train, val, test = base.levels
```

**A different network.** Keeping the name `rnn1` means that the graphs and the optimizer don't have to change.

```python
MY_GRU = dataclasses.replace(
    base,
    nodes={
        **base.nodes,
        "rnn1": GRULayer(n=64, use_bias=True, use_random_init=False, time_constant="meta1_rnn1_time_constant"),
    },
)
```

**A different starting learning rate.**

```python
MY_START = dataclasses.replace(
    base,
    hyperparameters={
        **base.hyperparameters,
        "meta1_sgd1_lr": dataclasses.replace(base.hyperparameters["meta1_sgd1_lr"], value=0.01),
    },
)
```

**Learn weight decay as well as the learning rate.** Add its name to `target` at level 1.

```python
MY_LR_AND_WD = dataclasses.replace(
    base,
    levels=[
        train,
        dataclasses.replace(
            val,
            learner=dataclasses.replace(
                val.learner,
                optimizer={
                    "meta2_adam1": dataclasses.replace(
                        val.learner.optimizer["meta2_adam1"],
                        target=frozenset({"meta1_sgd1_lr", "meta1_sgd1_wd"}),
                    ),
                },
            ),
        ),
        test,
    ],
)
```

**A different stabilizer.** This one uses plain RTRL with only the unstable directions clipped.

```python
MY_SPECTRAL = dataclasses.replace(
    base,
    levels=[
        train,
        dataclasses.replace(
            val,
            learner=dataclasses.replace(
                val.learner,
                optimizer_learner=dataclasses.replace(
                    val.learner.optimizer_learner,
                    method=dataclasses.replace(
                        val.learner.optimizer_learner.method,
                        beta=1.0,
                        damping=0.0,
                        unit_circle_clip=SpectralClip(margin=0.999, num_matvecs=20, residual_tol=1e-3, ends="both"),
                    ),
                ),
            ),
        ),
        test,
    ],
)
```

**No OHO, as a baseline.** The hyperparameters keep their starting values.

```python
MY_BASELINE = dataclasses.replace(
    base,
    levels=[
        train,
        dataclasses.replace(
            val,
            learner=dataclasses.replace(
                val.learner,
                optimizer_learner=GradientConfig(
                    method=IdentityLearnerConfig(bptt_config=BPTTConfig(None)),
                    add_clip=None,
                    scale=1.0,
                    hessian_mode="exact",
                ),
                optimizer={},
            ),
        ),
        test,
    ],
)
```

Before a long run, shrink the data as in `MY_FIRST_RUN` and check that it finishes. If the process is killed for lack of memory, lower the batch size.

## Which config to start from

| I want | Start from |
|---|---|
| A quick check that everything works | `OHO_RNN32_TEST` |
| OHO on an RNN, GRU or LSTM with sequential CIFAR10 | `OHO_RNN256_CIFAR10`, `OHO_GRU128_CIFAR10`, `OHO_LSTM128_CIFAR10` |
| The same RNN without OHO | `RNN256_CIFAR10` |
| OHO on an RNN with sequential MNIST | `OHO_RNN32`, `OHO_RNN256_V3`, or `OHO_RNN1_32_RNN2_32` for two layers |
| Adam as the inner optimizer | `OHO_RNN32_ADAM` |
| Clipping unstable directions, with natural gradient on the hyperparameters | `OHO_RNN32_EDGE_BOUND`, `OHO_RNN256_CIFAR10_EDGE_BOUND`, `OHO_LSTM32_EDGE_BOUND` |
| OHO on the KL weight of a VAE, bar images | `SOS_BETA_OHO`, and the other `SOS_...` configs for other network sizes |
| OHO on a VAE with MNIST | `VAE_BETA_OHO` (KL weight, learning rate and weight decay), `VAE_LR_OHO` (learning rates only) |
| A VAE without OHO | `VAE_BASELINE`, `VAE_BASELINE_ADAM`, `VAE_BASELINE_MLP` |
| An RNN with an external memory, no OHO | `MEMSCAN`, `NTM_COPY_MEMSCAN` |

The CIFAR10 configs are the current versions of the experiments in the writeup. They are not the exact runs: those used commit `607f82b`, plain SGD to update the hyperparameters and no damping, while these use Adam and a damping of `1e-4`.

`SOS_BETA_OHO` has no gradient clipping at level 0 and can diverge as it stands. The sweeps in the writeup turned it on, with `add_clip=HardClip(1.0)` in the level 0 `model_learner`.

## Reading the results

Metric names follow `<phase>/level<n>/<metric>`, and the numbers at the end are batch indices, all zero for a single task.

| Name | Meaning |
|---|---|
| `train/level0/loss/0/0/0` | training loss |
| `train/level1/loss/0/0/0` | validation loss |
| `train/level2/loss/0/0/0` | test loss during training |
| `eval_accumulated/level2/loss/0/0/0` | **final test loss**, averaged over the test set. The sweeps compare this one. |
| `train/level1/learning_rate/<name>/0/0/0/0` | a hyperparameter over time, also for `weight_decay`, `momentum` and `kl_regularizer_beta` |
| `train/level1/meta_gradient_norm/0` | size of the hyperparameter gradient |
| `train/level1/influence_column_norm/...` | size of the influence tensor, one per learned hyperparameter. If this grows exponentially, the run is about to blow up. Needs `track_logs.influence_tensor_norm=True`. |

Classification runs also log `accuracy`, and VAE runs log `kl` and `elbo_loss`. If the training loss becomes NaN or infinite, training stops and prints `[abort]`.

Loggers are switched on in `logger_config`:

| Logger | Output |
|---|---|
| `sqlite` | `metrics_<id>.sqlite` with a view `scalars(series, iteration, value, run_label)`. `main.py` always turns it on. |
| `hdf5` | `metrics_<id>.h5`. Cluster only. |
| `clearml` | The ClearML web page. Cluster only. |
| `console` | Prints every value. |
| `matplotlib` | PNG files in `save_dir`. Good for images, not for scalars (see [known problems](#known-problems)). |

With `sqlite` or `hdf5`, sample plots are saved next to the metrics in `images_<id>/`.

## Running on the cluster

Sweeps go through a ClearML server. This part is tied to the lab's setup: the project names, the queues `willyp` and `services`, the base task IDs and the `/scratch/wlp9800` paths are written into the scripts, so change them for your own account. You need a working `clearml.conf` (run `clearml-init`).

Commit and push your code before step 2. The cluster checks out the commit that the base task recorded.

**1. Upload the config.** Put its name in the list at the bottom of `configs.py`, with `clearml_run=False`, and run from `src/`

```bash
python configs.py
```

This stores it as JSON in the ClearML model registry, project `oho`, and prints its model ID.

**2. Register a base task.** Because `clearml_run` is `False`, this creates the task and returns without training (also from `src/`):

```bash
python main_clearml.py --config-name MY_GRU --cache-dir ~/.cache/jax_oho --skip-jitter
```

`--config-name` takes the latest upload with that name, and `--config-id` pins an exact one. To run a config directly on a queue, upload it with `clearml_run=True` and add `--queue <name>`.

**3. Sweep.** A sweep script clones the base task and overrides fields by their path in the config. It has to set `config/clearml_run` to `True`. `sweeps/e07_sanity_oho_lstm_cifar10.py` is the simplest one to copy and `sweeps/e01_sos.py` the most complete. Put your base task ID in `BASE_TASK_ID`, then try one short run first, from the top of the repository:

```bash
python sweeps/e07_sanity_oho_lstm_cifar10.py --test
```

Some paths:

```python
"config/seed/global_seed"
"config/hyperparameters/meta1_sgd1_lr/value"
"config/levels/1/learner/optimizer_learner/method/beta"
"config/levels/1/learner/optimizer/meta2_adam1/target"       # a list of names
"config/levels/1/learner/optimizer_learner/method/_type"     # switches the learning rule
```

`_type` holds the class name. If you change it, also set every field that the new class needs, as `e02_sos_wd_no_oho.py` does to turn OHO off.

**Change one field of an uploaded config** without editing `configs.py`:

```bash
python edit_config.py --base-id <model id> --name MY_GRU_lr01 --set hyperparameters/meta1_sgd1_lr/value=0.01
```

**Resume.** With `checkpoint_every_n_epochs` above 0, a requeued task continues from its last checkpoint. `--resume-model-id` starts a new task from the state in an existing checkpoint, with the step count back at 0.

Time, memory and GPU requests come from `SlurmParams` in `main_clearml.py` and can be overridden in a sweep as `slurm/time`, `slurm/gpu` and so on.

## How the code is laid out

```
src/
  configs.py            all experiments, and helpers that build VAE networks
  main.py               run one config locally
  main_clearml.py       run one config through ClearML
  upload_configs.py     used by configs.py to upload
  edit_config.py        change fields of an uploaded config
  meta_learn_lib/
    config.py           the definition of every config field
    config_converter.py config to JSON and back
    app.py              the training loop, then the final evaluation
    datasets.py         datasets, splits and the data loader
    create_env.py       builds the starting state and the resets
    env.py              the state: weights, hyperparameters, influence tensors, optimizer states
    create_interface.py says where each name lives in that state
    inference.py        runs the network graph
    loss_function.py    losses and logged metrics
    learning.py         RTRL and its variants, UORO, RFLO, BPTT, and the nesting of levels
    optimizer.py        SGD, Adam, exponentiated gradient, gradient clipping
    sample.py, disentanglement.py    sample plots and VAE metrics
    logger.py, checkpoint.py
  tests/
sweeps/                 sweep scripts and the notebooks that analyze them
sweep_oho.py, sweep_fixed.py, bulk_upload.py, task_upload.py    older scripts
```

What happens in a run: `app.run` builds the data and the state, `create_meta_learner` in `learning.py` turns the list of levels into one function, and JAX compiles that function and calls it on each batch. `create_meta_learner` goes through the levels from the bottom up. Each time, it takes the step of the level below, wraps it in the chosen learning rule and adds an optimizer update.

To add a **learning rule**: define its config in `config.py` and add it to `GradientMethod`, add it to the matching list in `config_converter.py`, give it a place to store its state in `create_interface.py` and `create_env.py`, then write it in `learning.py` and add it to `dispatch_learner`. `tikhonov_rtrl` is a good one to copy. A new **layer** goes into `config.py`, `config_converter.py`, `create_env.py` (output size and weights), `create_interface.py` and `inference.py`. Having to touch this many files is the reason for the rewrite.

## Tests

```bash
cd src
python -m pytest tests -m "not slow"     # a few minutes on a CPU
python -m pytest tests                   # everything
```

`test_correctness.py` is the important one. It compares RTRL with BPTT through the same training steps. The parity tests and the VAE tests read MNIST from `/scratch/wlp9800/datasets`.

## Known problems

- **UORO and RFLO crash** with `'UOROConfig' object has no attribute 'damping'`. `uoro` and `rflo` in `learning.py` read `config.damping` and `config.beta`, which have moved to `config.rtrl_config`. This affects all `OHO_UORO_...` and `OHO_RFLO_...` configs. The UORO here is also noisier than it should be, which `paralens_rewrite` fixes.
- **`sweep_oho.py` does not match the current configs.** It asks for `RTRLFiniteHvpConfig`, which no longer exists. The same thing is now `RTRLConfig` with `use_finite_hvp` set.
- **`task_upload.py` and `bulk_upload.py` expect an older HDF5 layout** and fail on files written by the current logger.
- **The matplotlib logger draws every scalar of a run as one line.** Use SQLite for curves.
- **`sweeps/README.md` is out of date.** Its experiment numbers do not match the scripts. The comments in each script are correct.
- **The right `beta` in `RTRLConfig` depends on the problem.** `0.1` was enough for two hyperparameters on an RNN and not for three on a VAE.
