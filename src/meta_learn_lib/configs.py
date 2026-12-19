import math
from dataclasses import replace

from .blocks.classifiers import *
from .blocks.data import *
from .blocks.delay_add import *
from .blocks.feedforward import *
from .blocks.inner_steps import *
from .blocks.inputs import *
from .blocks.memscan import *
from .blocks.names import *
from .blocks.readouts import *
from .blocks.rnn import *
from .blocks.setups import *
from .blocks.vae import *
from .choices.activations import *
from .choices.clips import *
from .choices.cuts import *
from .choices.initializers import *
from .choices.momenta import *
from .choices.priors import *
from .choices.products import *
from .choices.starters import *
from .choices.step_changes import *
from .choices.summaries import *
from .data.constants import *
from .data.datasets import *
from .data.streams import *
from .data.pools import *
from .environment.when import *
from .library.layers import *
from .library.learning_rules import *
from .library.losses import *
from .library.optimizers import *
from .library.reparametrizations import *
from .library.wiring import *
from .logs.logs import *
from .reports.disentanglement import *
from .runner.run import *

LABEL_MASK = -1.0
UNLABELED_MASK = -100.0
DATA_ROOT = "/scratch/wlp9800/datasets/data"
LOG_ROOT = "/scratch/wlp9800/offline_logs"
CHECKPOINT_ROOT = "/scratch/wlp9800/datasets/checkpoints"

RNN32_ROWS = 28
RNN32_COLUMNS = 28
RNN32_CLASSES = 10
RNN32_HIDDEN = 32
RNN32_TRAIN_BATCH = 100
RNN32_VALIDATION_BATCH = 100
RNN32_TEST_POOL = 10_000
RNN32_TEST_BATCH = 100
RNN32_TEST_BATCHES = math.ceil(RNN32_TEST_POOL / RNN32_TEST_BATCH)
RNN32_TRACE_SAMPLES = 8
RNN32_GRU_WEIGHTS = GRU_LAYER_WEIGHTS | READOUT_WEIGHTS
RNN32_LSTM_WEIGHTS = LSTM_LAYER_WEIGHTS | READOUT_WEIGHTS
RNN32_WEIGHTS = RNN_LAYER_WEIGHTS | READOUT_WEIGHTS
RNN32_CARRIED = RNN_LAYER_CARRIED
RNN32_MAPPED = RNN32_CARRIED | {"x", "tgt"}
RNN32_OWN = RNN32_MAPPED | PASS_OWN | {"clip"}
RNN32_META_TARGETS = frozenset({"lr"})
RNN32_TRAINING_HARD_CLIP = 1.0
RNN32_VALIDATION_HARD_CLIP = 1.0
RNN32_INNER_LEARNING_RATE = 0.001
RNN32_INNER_WEIGHT_DECAY = 0.00001
RNN32_INNER_MOMENTUM = 0.0
RNN32_INNER_ADAM_B2 = 0.999
RNN32_INNER_ADAM_EPS = 1e-8
RNN32_INNER_ADAM_EPS_ROOT = 1e-8
RNN32_META_LEARNING_RATE = 0.0001
RNN32_META_WEIGHT_DECAY = 0.0
RNN32_META_MOMENTUM = 0.95
RNN32_META_B2 = 0.9999
RNN32_META_EPS = 1e-8
RNN32_META_EPS_ROOT = 0.0
RNN32_META_LOW = 0.0
OHO_RNN32_DAMPED_MU = 1e-4
OHO_RNN32_MIXED_BETA = 0.01
OHO_RNN32_FINITE_DIFFERENCE_EPSILON = 1e-3
RNN32_TRAIN_EXAMPLES = 50_000
RNN32_VALIDATION_EXAMPLES = 10_000
RNN32_SPLIT_SEED = 1
OHO_RNN32_STEPS_PER_CALL = 500
OHO_RNN32_CALLS = 100
OHO_RNN32_GLOBAL_SEED = 14
OHO_RNN32_PARAMETER_SEED = 1
OHO_RNN32_LOADER_SEED = 1
OHO_RNN32_PREFETCH_BUFFER_SIZE = 2
OHO_RNN32_CHECKPOINT_EVERY = 25
OHO_RNN32_LOG_EVERY = 1
OHO_RNN32_ROW_TRACE_SAMPLER_EVERY = 1

rnn32_layer_gru = gru_layer(
    n_in=RNN32_COLUMNS,
    hidden=RNN32_HIDDEN,
)
rnn32_layer_lstm = lstm_layer(
    n_in=RNN32_COLUMNS,
    hidden=RNN32_HIDDEN,
)
rnn32_layer = rnn_layer(
    n_in=RNN32_COLUMNS,
    hidden=RNN32_HIDDEN,
)
rnn32_readout = linear_readout(
    n_in=RNN32_HIDDEN,
    classes=RNN32_CLASSES,
)
rnn32_example = classifier(
    features=row_states(
        layer=rnn32_layer,
        name="x",
        columns=RNN32_COLUMNS,
        rows=RNN32_ROWS,
    )
    >> last(),
    readout=rnn32_readout,
    target="tgt",
    label_mask=LABEL_MASK,
)
rnn32_training = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TRAIN_BATCH,
    reduce=masked_mean(),
).reparam(
    gradient_clip(
        names=RNN32_WEIGHTS,
        kind=HardClip(RNN32_TRAINING_HARD_CLIP),
        memory="clip",
    )
)
rnn32_validation = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_VALIDATION_BATCH,
    reduce=masked_mean(),
).reparam(
    gradient_clip(
        names=RNN32_WEIGHTS,
        kind=HardClip(RNN32_VALIDATION_HARD_CLIP),
        memory="clip",
    )
)
rnn32_test = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TEST_BATCH,
    reduce=masked_mean(),
)
rnn32_inner_adam = adam(
    trained=(RNN32_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(RNN32_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(RNN32_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(RNN32_INNER_MOMENTUM)),
    b2=RNN32_INNER_ADAM_B2,
    eps=RNN32_INNER_ADAM_EPS,
    eps_root=RNN32_INNER_ADAM_EPS_ROOT,
    optstate="opt",
)
rnn32_inner = sgd(
    trained=(RNN32_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(RNN32_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(RNN32_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(RNN32_INNER_MOMENTUM)),
    optstate="opt",
)
rnn32_meta_sgd = projected(
    opt=gradient_logged(
        opt=sgd(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(RNN32_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(RNN32_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(RNN32_META_MOMENTUM)),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=RNN32_META_LOW,
    high=math.inf,
)
rnn32_meta_exponentiated_sgd = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(RNN32_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(RNN32_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(RNN32_META_MOMENTUM)),
            momentum_kind=HeavyBall(),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=RNN32_META_LOW,
    high=math.inf,
)
rnn32_meta_exponentiated_adam = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(RNN32_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(RNN32_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(RNN32_META_MOMENTUM)),
            momentum_kind=AdamMoments(
                b2=RNN32_META_B2,
                eps=RNN32_META_EPS,
                eps_root=RNN32_META_EPS_ROOT,
            ),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=RNN32_META_LOW,
    high=math.inf,
)
rnn32_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(RNN32_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(RNN32_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(RNN32_META_MOMENTUM)),
            b2=RNN32_META_B2,
            eps=RNN32_META_EPS,
            eps_root=RNN32_META_EPS_ROOT,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=RNN32_META_LOW,
    high=math.inf,
)
oho_rnn32 = oho(
    training=rnn32_training,
    validation=rnn32_validation,
    test=rnn32_test,
    weights=RNN32_WEIGHTS,
    train_to_reset=RNN32_CARRIED,
    validation_to_reset=RNN32_CARRIED,
    test_to_reset=RNN32_CARRIED,
    train_own=RNN32_OWN,
    validation_own=RNN32_OWN,
    test_own=RNN32_OWN,
    targets=RNN32_META_TARGETS,
    inner=rnn32_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=RNN32_META_TARGETS,
                states=rnn32_inner.state,
                influence="influence_of_lr",
            ),
            changes=(
                Damped(mu=OHO_RNN32_DAMPED_MU),
                Mixed(beta=OHO_RNN32_MIXED_BETA),
            ),
        ),
        epsilon=OHO_RNN32_FINITE_DIFFERENCE_EPSILON,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_lr",
        targets=RNN32_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta=rnn32_meta,
)
rnn32_baseline = baseline(
    training=rnn32_training,
    validation=rnn32_validation,
    test=rnn32_test,
    weights=RNN32_WEIGHTS,
    train_to_reset=RNN32_CARRIED,
    validation_to_reset=RNN32_CARRIED,
    test_to_reset=RNN32_CARRIED,
    train_own=RNN32_OWN,
    validation_own=RNN32_OWN,
    test_own=RNN32_OWN,
    learner=rnn32_inner,
)
rnn32_evaluated = whole_pool_test(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    batch=RNN32_TEST_BATCH,
    batches=RNN32_TEST_BATCHES,
    reduce=masked_mean(),
    weights=RNN32_WEIGHTS,
    to_reset=RNN32_CARRIED,
    own=RNN32_OWN,
)
rnn32_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Patches(height=1, width=RNN32_COLUMNS),
    spurious_pixel=False,
)
rnn32_train_stream, rnn32_validation_stream, rnn32_test_stream = image_file_streams(
    dataset=rnn32_train_data,
    names=("x", "tgt"),
    sizes=(RNN32_TRAIN_EXAMPLES, RNN32_VALIDATION_EXAMPLES),
    test_size=RNN32_TEST_POOL,
    seed=RNN32_SPLIT_SEED,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
)
OHO_RNN32 = Experiment(
    program=oho_rnn32,
    streams=(rnn32_train_stream, rnn32_validation_stream, rnn32_test_stream),
    root=DATA_ROOT,
    steps_per_call=OHO_RNN32_STEPS_PER_CALL,
    calls=OHO_RNN32_CALLS,
    global_seed=OHO_RNN32_GLOBAL_SEED,
    parameter_seed=OHO_RNN32_PARAMETER_SEED,
    loader_seed=OHO_RNN32_LOADER_SEED,
    prefetch_buffer_size=OHO_RNN32_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=OHO_RNN32_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=OHO_RNN32_LOG_EVERY,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(
        row_trace_sampler(
            layer=rnn32_layer,
            readout=rnn32_readout,
            name="x",
            columns=RNN32_COLUMNS,
            rows=RNN32_ROWS,
            classes=RNN32_CLASSES,
            samples=RNN32_TRACE_SAMPLES,
            weights=RNN32_WEIGHTS,
            carried=RNN32_CARRIED,
            pool=Examples(dataset=rnn32_train_data, names=("x", "tgt")),
            padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
            every=OHO_RNN32_ROW_TRACE_SAMPLER_EVERY,
        ),
    ),
)
OHO_RNN32_EVALUATION = evaluated_once(
    training=OHO_RNN32,
    program=rnn32_evaluated,
    stream=rnn32_test_stream,
)
OHO_RNN32_TRIAL = Trial(
    training=OHO_RNN32,
    evaluation=OHO_RNN32_EVALUATION,
)
RNN32_BASELINE_TRIAL = Trial(
    training=replace(
        OHO_RNN32,
        program=rnn32_baseline,
    ),
    evaluation=OHO_RNN32_EVALUATION,
)

VAE_LATENT = 2
VAE_PRIOR_MU = 0.0
VAE_PRIOR_LOG_VAR = 0.0
VAE_PRIOR = GaussianPrior(mu=VAE_PRIOR_MU, log_var=VAE_PRIOR_LOG_VAR)
VAE_TRAIN_BATCH = 1000
VAE_VALIDATION_BATCH = 1000
VAE_TEST_POOL = 10_000
VAE_TEST_BATCH = 1000
VAE_TEST_BATCHES = math.ceil(VAE_TEST_POOL / VAE_TEST_BATCH)
VAE_PRIOR_SAMPLES = 8
VAE_LATENT_SAMPLES = 512
VAE_GRID_PER_AXIS = 10
VAE_INTERPOLATION_PAIRS = 4
VAE_INTERPOLATION_STEPS = 10
VAE_DISENTANGLEMENT_SAMPLES = 10_000
VAE_META_TARGETS = frozenset({"beta", "lr", "wd"})
VAE_PADDING = {"image": UNLABELED_MASK, "label": LABEL_MASK}
VAE_ELBO_BETA = 1.0
VAE_LEARNER_LEARNING_RATE = 0.0003
VAE_LEARNER_WEIGHT_DECAY = 0.0
VAE_LEARNER_MOMENTUM = 0.0
VAE_LEARNER_ADAM_B2 = 0.999
VAE_LEARNER_ADAM_EPS = 1e-8
VAE_LEARNER_ADAM_EPS_ROOT = 0.0
VAE_TRAIN_EXAMPLES = 50_000
VAE_VALIDATION_EXAMPLES = 10_000
VAE_SPLIT_SEED = 1
VAE_BASELINE_STEPS_PER_CALL = 50
VAE_BASELINE_CALLS = 2_000
VAE_BASELINE_GLOBAL_SEED = 42
VAE_BASELINE_PARAMETER_SEED = 1
VAE_BASELINE_LOADER_SEED = 1
VAE_BASELINE_PREFETCH_BUFFER_SIZE = 2
VAE_BASELINE_CHECKPOINT_EVERY = 100
VAE_BASELINE_LOG_EVERY = 1
VAE_BASELINE_VAE_PRIOR_SAMPLER_EVERY = 10
VAE_BASELINE_VAE_LATENT_SAMPLER_EVERY = 10
VAE_BASELINE_VAE_GRID_SAMPLER_EVERY = 10
VAE_BASELINE_VAE_INTERPOLATION_SAMPLER_EVERY = 10
VAE_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY = 10

vae_example = vae_reconstruction_and_kl(
    latent=VAE_LATENT,
    prior=VAE_PRIOR,
    unlabeled_mask=UNLABELED_MASK,
)
vae_elbo = weighted_elbo(beta=VAE_ELBO_BETA)
vae_training = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_TRAIN_BATCH,
    reduce=vae_elbo,
)
vae_validation = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_VALIDATION_BATCH,
    reduce=vae_elbo,
)
vae_test = batched_loss(
    example=vae_example,
    mapped=VAE_MAPPED,
    size=VAE_TEST_BATCH,
    reduce=vae_elbo,
)
vae_learner_adam = adam(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(VAE_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(VAE_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(VAE_LEARNER_MOMENTUM)),
    b2=VAE_LEARNER_ADAM_B2,
    eps=VAE_LEARNER_ADAM_EPS,
    eps_root=VAE_LEARNER_ADAM_EPS_ROOT,
    optstate="opt",
)
vae_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(VAE_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(VAE_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(VAE_LEARNER_MOMENTUM)),
    optstate="opt",
)
vae_baseline = baseline(
    training=vae_training,
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN,
    validation_own=VAE_OWN,
    test_own=VAE_OWN,
    learner=vae_learner,
)
vae_evaluated = whole_pool_test(
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    batches=VAE_TEST_BATCHES,
    reduce=vae_elbo,
    weights=VAE_WEIGHTS,
    to_reset=VAE_CARRIED,
    own=VAE_OWN,
)
vae_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
vae_train_stream, vae_validation_stream, vae_test_stream = image_file_streams(
    dataset=vae_train_data,
    names=("image", "label"),
    sizes=(VAE_TRAIN_EXAMPLES, VAE_VALIDATION_EXAMPLES),
    test_size=VAE_TEST_POOL,
    seed=VAE_SPLIT_SEED,
    padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
)
VAE_BASELINE = Experiment(
    program=vae_baseline,
    streams=(vae_train_stream, vae_validation_stream, vae_test_stream),
    root=DATA_ROOT,
    steps_per_call=VAE_BASELINE_STEPS_PER_CALL,
    calls=VAE_BASELINE_CALLS,
    global_seed=VAE_BASELINE_GLOBAL_SEED,
    parameter_seed=VAE_BASELINE_PARAMETER_SEED,
    loader_seed=VAE_BASELINE_LOADER_SEED,
    prefetch_buffer_size=VAE_BASELINE_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=VAE_BASELINE_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=VAE_BASELINE_LOG_EVERY,
    log_title="vae_baseline",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(
        vae_prior_sampler(
            latent=VAE_LATENT,
            prior=VAE_PRIOR,
            samples=VAE_PRIOR_SAMPLES,
            pixels=vae_train_data.pixels,
            unlabeled_mask=UNLABELED_MASK,
            every=VAE_BASELINE_VAE_PRIOR_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_train_stream.pool,
            title="train_vae_latent",
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_validation_stream.pool,
            title="val_vae_latent",
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_LATENT_SAMPLES,
            pool=vae_test_stream.pool,
            title="test_vae_latent",
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_grid_sampler(
            latent=VAE_LATENT,
            prior=VAE_PRIOR,
            per_axis=VAE_GRID_PER_AXIS,
            pixels=vae_train_data.pixels,
            unlabeled_mask=UNLABELED_MASK,
            every=VAE_BASELINE_VAE_GRID_SAMPLER_EVERY,
        ),
        vae_interpolation_sampler(
            latent=VAE_LATENT,
            pairs=VAE_INTERPOLATION_PAIRS,
            steps=VAE_INTERPOLATION_STEPS,
            pool=Examples(dataset=vae_train_data, names=("image", "label")),
            pixels=vae_train_data.pixels,
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_INTERPOLATION_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_train_stream.pool,
            title="train_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_validation_stream.pool,
            title="val_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=vae_test_stream.pool,
            title="test_disentanglement",
            metrics={"tc": GaussianTotalCorrelation()},
            padding=VAE_PADDING,
            every=VAE_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
    ),
)
VAE_BASELINE_EVALUATION = evaluated_once(
    training=VAE_BASELINE,
    program=vae_evaluated,
    stream=vae_test_stream,
)
VAE_BASELINE_TRIAL = Trial(
    training=VAE_BASELINE,
    evaluation=VAE_BASELINE_EVALUATION,
)

VAE_OHO_ELBO_BETA = 0.00001
VAE_OHO_INNER_LEARNING_RATE = 0.00001
VAE_OHO_INNER_WEIGHT_DECAY = 0.00001
VAE_OHO_INNER_MOMENTUM = 0.0
VAE_OHO_INNER_ADAM_B2 = 0.999
VAE_OHO_INNER_ADAM_EPS = 1e-8
VAE_OHO_INNER_ADAM_EPS_ROOT = 1e-8
VAE_OHO_META_LEARNING_RATE = 0.001
VAE_OHO_META_WEIGHT_DECAY = 0.0
VAE_OHO_META_MOMENTUM = 0.9
VAE_OHO_META_B2 = 0.999
VAE_OHO_META_EPS = 1e-8
VAE_OHO_META_EPS_ROOT = 0.0
VAE_OHO_META_LOW = 0.0
OHO_VAE_DAMPED_MU = 1e-3
OHO_VAE_MIXED_BETA = 0.1
OHO_VAE_FINITE_DIFFERENCE_EPSILON = 1e-3

vae_oho_elbo = weighted_elbo(beta=VAE_OHO_ELBO_BETA)
vae_oho_inner_adam = adam(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(VAE_OHO_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(VAE_OHO_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(VAE_OHO_INNER_MOMENTUM)),
    b2=VAE_OHO_INNER_ADAM_B2,
    eps=VAE_OHO_INNER_ADAM_EPS,
    eps_root=VAE_OHO_INNER_ADAM_EPS_ROOT,
    optstate="opt",
)
vae_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(VAE_OHO_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(VAE_OHO_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(VAE_OHO_INNER_MOMENTUM)),
    optstate="opt",
)
vae_oho_meta_sgd = projected(
    opt=gradient_logged(
        opt=sgd(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(VAE_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(VAE_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(VAE_OHO_META_MOMENTUM)),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=VAE_OHO_META_LOW,
    high=math.inf,
)
vae_oho_meta_adam = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(VAE_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(VAE_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(VAE_OHO_META_MOMENTUM)),
            b2=VAE_OHO_META_B2,
            eps=VAE_OHO_META_EPS,
            eps_root=VAE_OHO_META_EPS_ROOT,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=VAE_OHO_META_LOW,
    high=math.inf,
)
vae_oho_meta_exponentiated_sgd = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(VAE_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(VAE_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(VAE_OHO_META_MOMENTUM)),
            momentum_kind=HeavyBall(),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=VAE_OHO_META_LOW,
    high=math.inf,
)
vae_oho_meta = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(VAE_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(VAE_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(VAE_OHO_META_MOMENTUM)),
            momentum_kind=AdamMoments(
                b2=VAE_OHO_META_B2,
                eps=VAE_OHO_META_EPS,
                eps_root=VAE_OHO_META_EPS_ROOT,
            ),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=VAE_OHO_META_LOW,
    high=math.inf,
)
oho_vae = oho(
    training=batched_loss(
        example=vae_example,
        mapped=VAE_MAPPED,
        size=VAE_TRAIN_BATCH,
        reduce=vae_oho_elbo,
    ),
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN,
    validation_own=VAE_HELD_OUT_OWN,
    test_own=VAE_HELD_OUT_OWN,
    targets=VAE_META_TARGETS,
    inner=vae_oho_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=vae_oho_inner.state,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=OHO_VAE_DAMPED_MU),
                Mixed(beta=OHO_VAE_MIXED_BETA),
            ),
        ),
        epsilon=OHO_VAE_FINITE_DIFFERENCE_EPSILON,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta=vae_oho_meta,
)
vae_oho_evaluated = whole_pool_test(
    example=vae_example,
    mapped=VAE_MAPPED,
    batch=VAE_TEST_BATCH,
    batches=VAE_TEST_BATCHES,
    reduce=vae_elbo,
    weights=VAE_WEIGHTS,
    to_reset=VAE_CARRIED,
    own=VAE_HELD_OUT_OWN,
)
OHO_VAE = replace(
    VAE_BASELINE,
    program=oho_vae,
    log_title="oho_vae",
)
OHO_VAE_EVALUATION = replace(
    VAE_BASELINE_EVALUATION,
    program=vae_oho_evaluated,
    log_title="oho_vae",
)
OHO_VAE_TRIAL = Trial(
    training=OHO_VAE,
    evaluation=OHO_VAE_EVALUATION,
)

SOS_GRID_SIZE = 28
SOS_HOLE_X_LOW = 6.0
SOS_HOLE_X_HIGH = 22.0
SOS_HOLE_Y_LOW = 6.0
SOS_HOLE_Y_HIGH = 22.0
SOS_HOLE = Region(x_low=SOS_HOLE_X_LOW, x_high=SOS_HOLE_X_HIGH, y_low=SOS_HOLE_Y_LOW, y_high=SOS_HOLE_Y_HIGH)
SOS_WHOLE_X_LOW = 0.0
SOS_WHOLE_X_HIGH = 28.0
SOS_WHOLE_Y_LOW = 0.0
SOS_WHOLE_Y_HIGH = 28.0
SOS_WHOLE = Region(x_low=SOS_WHOLE_X_LOW, x_high=SOS_WHOLE_X_HIGH, y_low=SOS_WHOLE_Y_LOW, y_high=SOS_WHOLE_Y_HIGH)
SOS_PADDING = {"image": UNLABELED_MASK, "label": LABEL_MASK}
SOS_PRIOR_SAMPLES = 16
SOS_GRID_PER_AXIS = 10
SOS_DISENTANGLEMENT_METRICS_MUTUAL_INFORMATION_GAP_BINS = 20
SOS_DISENTANGLEMENT_METRICS_MODULARITY_BINS = 20
SOS_DISENTANGLEMENT_METRICS = {
    "mig": MutualInformationGap(bins=SOS_DISENTANGLEMENT_METRICS_MUTUAL_INFORMATION_GAP_BINS),
    "modularity": Modularity(bins=SOS_DISENTANGLEMENT_METRICS_MODULARITY_BINS),
    "tc": GaussianTotalCorrelation(),
}
SOS_TRAIN_DATA_SIGMA_X = 1.0
SOS_TRAIN_DATA_SIGMA_Y = 1.0
SOS_TRAIN_DATA_COUNT = 50_000
SOS_TRAIN_DATA_SEED = 0
SOS_VALIDATION_DATA_COUNT = 10_000
SOS_VALIDATION_DATA_SEED = 1
SOS_TEST_DATA_SEED = 2
SOS_LEARNER_LEARNING_RATE = 0.1
SOS_LEARNER_WEIGHT_DECAY = 0.0
SOS_LEARNER_MOMENTUM = 0.0
SOS_LEARNER_ADAM_B2 = 0.999
SOS_LEARNER_ADAM_EPS = 1e-8
SOS_LEARNER_ADAM_EPS_ROOT = 0.0
SOS_BASELINE_HARD_CLIP = 1.0
SOS_BASELINE_CALLS = 1_000
SOS_BASELINE_VAE_PRIOR_SAMPLER_EVERY = 10
SOS_BASELINE_VAE_LATENT_SAMPLER_EVERY = 10
SOS_BASELINE_VAE_DEFORMATION_SAMPLER_EVERY = 10
SOS_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY = 10
SOS_BASELINE_VAE_GRID_SAMPLER_EVERY = 10
SOS_BASELINE_VAE_INTERPOLATION_SAMPLER_EVERY = 10
SOS_OHO_INNER_LEARNING_RATE = 0.1
SOS_OHO_INNER_WEIGHT_DECAY = 0.000001
SOS_OHO_INNER_MOMENTUM = 0.0
SOS_OHO_INNER_ADAM_B2 = 0.999
SOS_OHO_INNER_ADAM_EPS = 1e-8
SOS_OHO_INNER_ADAM_EPS_ROOT = 1e-8
SOS_OHO_META_LEARNING_RATE = 0.0001
SOS_OHO_META_WEIGHT_DECAY = 0.0
SOS_OHO_META_MOMENTUM = 0.99
SOS_OHO_META_B2 = 0.999
SOS_OHO_META_EPS = 1e-8
SOS_OHO_META_EPS_ROOT = 0.0
SOS_OHO_META_LOW = 0.0
OHO_SOS_HARD_CLIP = 1.0
OHO_SOS_DAMPED_MU = 1e-4
OHO_SOS_MIXED_BETA = 0.1
OHO_SOS_FINITE_DIFFERENCE_EPSILON = 1e-3

sos_train_data = Sos(
    grid_size=SOS_GRID_SIZE,
    sigma_x=SOS_TRAIN_DATA_SIGMA_X,
    sigma_y=SOS_TRAIN_DATA_SIGMA_Y,
    centers=Outside(region=SOS_HOLE, count=SOS_TRAIN_DATA_COUNT),
    seed=SOS_TRAIN_DATA_SEED,
)
sos_validation_data = replace(
    sos_train_data,
    centers=Inside(region=SOS_HOLE, count=SOS_VALIDATION_DATA_COUNT),
    seed=SOS_VALIDATION_DATA_SEED,
)
sos_test_data = replace(
    sos_train_data,
    centers=Everywhere(count=VAE_TEST_POOL),
    seed=SOS_TEST_DATA_SEED,
)
sos_train_stream, sos_validation_stream, sos_test_stream = three_streams(
    train=Examples(dataset=sos_train_data, names=("image", "label")),
    validation=Examples(dataset=sos_validation_data, names=("image", "label")),
    test=Examples(dataset=sos_test_data, names=("image", "label")),
    shuffle=True,
    padding=SOS_PADDING,
)
sos_learner_adam = adam(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(SOS_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(SOS_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(SOS_LEARNER_MOMENTUM)),
    b2=SOS_LEARNER_ADAM_B2,
    eps=SOS_LEARNER_ADAM_EPS,
    eps_root=SOS_LEARNER_ADAM_EPS_ROOT,
    optstate="opt",
)
sos_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(SOS_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(SOS_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(SOS_LEARNER_MOMENTUM)),
    optstate="opt",
)
sos_baseline = baseline(
    training=vae_training.reparam(
        gradient_clip(
            names=VAE_WEIGHTS,
            kind=HardClip(SOS_BASELINE_HARD_CLIP),
            memory="clip",
        )
    ),
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN | {"clip"},
    validation_own=VAE_OWN,
    test_own=VAE_OWN,
    learner=sos_learner,
)
SOS_BASELINE = replace(
    VAE_BASELINE,
    program=sos_baseline,
    streams=(sos_train_stream, sos_validation_stream, sos_test_stream),
    calls=SOS_BASELINE_CALLS,
    log_title="sos_baseline",
    samplers=(
        vae_prior_sampler(
            latent=VAE_LATENT,
            prior=VAE_PRIOR,
            samples=SOS_PRIOR_SAMPLES,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            every=SOS_BASELINE_VAE_PRIOR_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_train_stream.pool,
            title="train_vae_latent",
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_validation_stream.pool,
            title="val_vae_latent",
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_latent_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_LATENT_SAMPLES,
            pool=sos_test_stream.pool,
            title="test_vae_latent",
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_LATENT_SAMPLER_EVERY,
        ),
        vae_deformation_sampler(
            latent=VAE_LATENT,
            per_axis=SOS_GRID_PER_AXIS,
            pool=Examples(
                dataset=replace(
                    sos_train_data,
                    centers=OnGrid(region=SOS_WHOLE, per_axis=SOS_GRID_PER_AXIS),
                ),
                names=("image", "label"),
            ),
            label_names=("cx", "cy"),
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_DEFORMATION_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_train_stream.pool,
            title="train_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_validation_stream.pool,
            title="val_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
        vae_disentanglement_sampler(
            latent=VAE_LATENT,
            label_shape=(2,),
            samples=VAE_DISENTANGLEMENT_SAMPLES,
            pool=sos_test_stream.pool,
            title="test_disentanglement",
            metrics=SOS_DISENTANGLEMENT_METRICS,
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_DISENTANGLEMENT_SAMPLER_EVERY,
        ),
        vae_grid_sampler(
            latent=VAE_LATENT,
            prior=VAE_PRIOR,
            per_axis=VAE_GRID_PER_AXIS,
            pixels=Raw(),
            unlabeled_mask=UNLABELED_MASK,
            every=SOS_BASELINE_VAE_GRID_SAMPLER_EVERY,
        ),
        vae_interpolation_sampler(
            latent=VAE_LATENT,
            pairs=VAE_INTERPOLATION_PAIRS,
            steps=VAE_INTERPOLATION_STEPS,
            pool=sos_train_stream.pool,
            pixels=Raw(),
            padding=SOS_PADDING,
            every=SOS_BASELINE_VAE_INTERPOLATION_SAMPLER_EVERY,
        ),
    ),
)
SOS_BASELINE_EVALUATION = replace(
    VAE_BASELINE_EVALUATION,
    streams=(sos_test_stream,),
    log_title="sos_baseline",
)
SOS_BASELINE_TRIAL = Trial(
    training=SOS_BASELINE,
    evaluation=SOS_BASELINE_EVALUATION,
)
sos_oho_inner_adam = adam(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(SOS_OHO_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(SOS_OHO_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(SOS_OHO_INNER_MOMENTUM)),
    b2=SOS_OHO_INNER_ADAM_B2,
    eps=SOS_OHO_INNER_ADAM_EPS,
    eps_root=SOS_OHO_INNER_ADAM_EPS_ROOT,
    optstate="opt",
)
sos_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(SOS_OHO_INNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(SOS_OHO_INNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(SOS_OHO_INNER_MOMENTUM)),
    optstate="opt",
)
sos_oho_meta_sgd = projected(
    opt=gradient_logged(
        opt=sgd(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(SOS_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(SOS_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(SOS_OHO_META_MOMENTUM)),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=SOS_OHO_META_LOW,
    high=math.inf,
)
sos_oho_meta_exponentiated_sgd = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(SOS_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(SOS_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(SOS_OHO_META_MOMENTUM)),
            momentum_kind=HeavyBall(),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=SOS_OHO_META_LOW,
    high=math.inf,
)
sos_oho_meta_exponentiated_adam = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(SOS_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(SOS_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(SOS_OHO_META_MOMENTUM)),
            momentum_kind=AdamMoments(
                b2=SOS_OHO_META_B2,
                eps=SOS_OHO_META_EPS,
                eps_root=SOS_OHO_META_EPS_ROOT,
            ),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=SOS_OHO_META_LOW,
    high=math.inf,
)
sos_oho_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(SOS_OHO_META_LEARNING_RATE)),
            weight_decay=("meta_wd", Constant(SOS_OHO_META_WEIGHT_DECAY)),
            momentum=("meta_mom", Constant(SOS_OHO_META_MOMENTUM)),
            b2=SOS_OHO_META_B2,
            eps=SOS_OHO_META_EPS,
            eps_root=SOS_OHO_META_EPS_ROOT,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=SOS_OHO_META_LOW,
    high=math.inf,
)
oho_sos = oho(
    training=vae_training.reparam(
        gradient_clip(
            names=VAE_WEIGHTS,
            kind=HardClip(OHO_SOS_HARD_CLIP),
            memory="clip",
        )
    ),
    validation=vae_validation,
    test=vae_test,
    weights=VAE_WEIGHTS,
    train_to_reset=VAE_CARRIED,
    validation_to_reset=VAE_CARRIED,
    test_to_reset=VAE_CARRIED,
    train_own=VAE_OWN | {"clip"},
    validation_own=VAE_HELD_OUT_OWN,
    test_own=VAE_HELD_OUT_OWN,
    targets=VAE_META_TARGETS,
    inner=sos_oho_inner,
    inner_steps=Once(),
    rule=finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=sos_oho_inner.state,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=OHO_SOS_DAMPED_MU),
                Mixed(beta=OHO_SOS_MIXED_BETA),
            ),
        ),
        epsilon=OHO_SOS_FINITE_DIFFERENCE_EPSILON,
        step=Relative(),
    ),
    after_step=influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    ),
    meta=sos_oho_meta,
)
OHO_SOS = replace(
    SOS_BASELINE,
    program=oho_sos,
    log_title="oho_sos",
)
OHO_SOS_EVALUATION = replace(
    SOS_BASELINE_EVALUATION,
    program=vae_oho_evaluated,
    log_title="oho_sos",
)
OHO_SOS_TRIAL = Trial(
    training=OHO_SOS,
    evaluation=OHO_SOS_EVALUATION,
)

MEMSCAN_PIXELS = 28 * 28
MEMSCAN_SLOTS = 32
MEMSCAN_CELL = 8
MEMSCAN_CLASSES = 10
MEMSCAN_TRAIN_BATCH = 100
MEMSCAN_VALIDATION_BATCH = 100
MEMSCAN_TEST_POOL = 10_000
MEMSCAN_TEST_BATCH = 100
MEMSCAN_TEST_BATCHES = math.ceil(MEMSCAN_TEST_POOL / MEMSCAN_TEST_BATCH)
MEMSCAN_WEIGHTS = LSTM_LAYER_WEIGHTS | READOUT_WEIGHTS
MEMSCAN_CARRIED = LSTM_LAYER_CARRIED | MEMSCAN_MEMORY
MEMSCAN_MAPPED = MEMSCAN_CARRIED | {"x", "tgt"}
MEMSCAN_OWN = MEMSCAN_MAPPED | PASS_OWN | {"clip"}
MEMSCAN_LEARNER_LEARNING_RATE = 0.001
MEMSCAN_LEARNER_WEIGHT_DECAY = 0.00001
MEMSCAN_LEARNER_MOMENTUM = 0.9
MEMSCAN_LEARNER_B2 = 0.999
MEMSCAN_LEARNER_EPS = 1e-8
MEMSCAN_LEARNER_EPS_ROOT = 0.0
MEMSCAN_TINY_HARD_CLIP = 1.0
MEMSCAN_TRAIN_EXAMPLES = 50_000
MEMSCAN_VALIDATION_EXAMPLES = 10_000
MEMSCAN_SPLIT_SEED = 1
MEMSCAN_TINY_STEPS_PER_CALL = 500
MEMSCAN_TINY_CALLS = 15
MEMSCAN_TINY_GLOBAL_SEED = 14
MEMSCAN_TINY_PARAMETER_SEED = 1
MEMSCAN_TINY_LOADER_SEED = 1
MEMSCAN_TINY_PREFETCH_BUFFER_SIZE = 2
MEMSCAN_TINY_CHECKPOINT_EVERY = 0
MEMSCAN_TINY_LOG_EVERY = 1

memscan_example = classifier(
    features=memscan_features(
        inner=lstm_layer(
            n_in=MEMSCAN_PIXELS + MEMSCAN_CELL,
            hidden=MEMSCAN_CELL,
        ),
        inputs=flat_image(
            name="x",
            image_shape=(1, 28, 28),
            pixels=MEMSCAN_PIXELS,
        ),
        slots=MEMSCAN_SLOTS,
        cell=MEMSCAN_CELL,
    ),
    readout=linear_readout(
        n_in=MEMSCAN_CELL,
        classes=MEMSCAN_CLASSES,
    ),
    target="tgt",
    label_mask=LABEL_MASK,
)
memscan_training = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_TRAIN_BATCH,
    reduce=masked_mean(),
)
memscan_validation = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_VALIDATION_BATCH,
    reduce=masked_mean(),
)
memscan_test = batched_loss(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    size=MEMSCAN_TEST_BATCH,
    reduce=masked_mean(),
)
memscan_learner_sgd = sgd(
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(MEMSCAN_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(MEMSCAN_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(MEMSCAN_LEARNER_MOMENTUM)),
    optstate="opt",
)
memscan_learner = adam(
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(MEMSCAN_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(MEMSCAN_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(MEMSCAN_LEARNER_MOMENTUM)),
    b2=MEMSCAN_LEARNER_B2,
    eps=MEMSCAN_LEARNER_EPS,
    eps_root=MEMSCAN_LEARNER_EPS_ROOT,
    optstate="opt",
)
memscan_tiny = baseline(
    training=memscan_training.reparam(
        gradient_clip(
            names=MEMSCAN_WEIGHTS,
            kind=HardClip(MEMSCAN_TINY_HARD_CLIP),
            memory="clip",
        )
    ),
    validation=memscan_validation,
    test=memscan_test,
    weights=MEMSCAN_WEIGHTS,
    train_to_reset=MEMSCAN_CARRIED,
    validation_to_reset=MEMSCAN_CARRIED,
    test_to_reset=MEMSCAN_CARRIED,
    train_own=MEMSCAN_OWN,
    validation_own=MEMSCAN_OWN,
    test_own=MEMSCAN_OWN,
    learner=memscan_learner,
)
memscan_evaluated = whole_pool_test(
    example=memscan_example,
    mapped=MEMSCAN_MAPPED,
    batch=MEMSCAN_TEST_BATCH,
    batches=MEMSCAN_TEST_BATCHES,
    reduce=masked_mean(),
    weights=MEMSCAN_WEIGHTS,
    to_reset=MEMSCAN_CARRIED,
    own=MEMSCAN_OWN,
)
memscan_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
memscan_train_stream, memscan_validation_stream, memscan_test_stream = image_file_streams(
    dataset=memscan_train_data,
    names=("x", "tgt"),
    sizes=(MEMSCAN_TRAIN_EXAMPLES, MEMSCAN_VALIDATION_EXAMPLES),
    test_size=MEMSCAN_TEST_POOL,
    seed=MEMSCAN_SPLIT_SEED,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
)
MEMSCAN_TINY = Experiment(
    program=memscan_tiny,
    streams=(memscan_train_stream, memscan_validation_stream, memscan_test_stream),
    root=DATA_ROOT,
    steps_per_call=MEMSCAN_TINY_STEPS_PER_CALL,
    calls=MEMSCAN_TINY_CALLS,
    global_seed=MEMSCAN_TINY_GLOBAL_SEED,
    parameter_seed=MEMSCAN_TINY_PARAMETER_SEED,
    loader_seed=MEMSCAN_TINY_LOADER_SEED,
    prefetch_buffer_size=MEMSCAN_TINY_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=MEMSCAN_TINY_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=MEMSCAN_TINY_LOG_EVERY,
    log_title="no_oho",
    logs=(Hdf5Log(directory=LOG_ROOT),),
    samplers=(),
)
MEMSCAN_TINY_EVALUATION = evaluated_once(
    training=MEMSCAN_TINY,
    program=memscan_evaluated,
    stream=memscan_test_stream,
)
MEMSCAN_TINY_TRIAL = Trial(
    training=MEMSCAN_TINY,
    evaluation=MEMSCAN_TINY_EVALUATION,
)

DELAY_ADD_FIRST = 15
DELAY_ADD_SECOND = 17
DELAY_ADD_HIDDEN = 32
DELAY_ADD_WINDOW = 16
DELAY_ADD_WEIGHTS = RNN_LAYER_WEIGHTS | READOUT_WEIGHTS
DELAY_ADD_RECURRENT = RNN_LAYER_WEIGHTS
DELAY_ADD_CARRIED = RNN_LAYER_CARRIED | {"influence"}
DELAY_ADD_NEVER_RESET = frozenset[str]()
DELAY_ADD_TEST_OWN = RNN_LAYER_CARRIED | {"x", "y"} | PASS_OWN
DELAY_ADD_PADDING = {"x": 0.0, "y": LABEL_MASK, "starts": 0.0}
DELAY_ADD_CELL_N_IN = 2
DELAY_ADD_READOUT_CLASSES = 2
DELAY_ADD_LEARNER_LEARNING_RATE = 0.001
DELAY_ADD_LEARNER_WEIGHT_DECAY = 0.0
DELAY_ADD_LEARNER_MOMENTUM = 0.9
DELAY_ADD_LEARNER_B2 = 0.999
DELAY_ADD_LEARNER_EPS = 1e-8
DELAY_ADD_LEARNER_EPS_ROOT = 0.0

delay_add_cell = rnn_layer(
    n_in=DELAY_ADD_CELL_N_IN,
    hidden=DELAY_ADD_HIDDEN,
)
delay_add_readout = linear_readout(
    n_in=DELAY_ADD_HIDDEN,
    classes=DELAY_ADD_READOUT_CLASSES,
)
delay_add_tracked = delay_add_cell.gradient(
    rtrl(
        targets=DELAY_ADD_RECURRENT,
        states=RNN_LAYER_CARRIED,
        influence="influence",
    )
)
delay_add_learner_sgd = sgd(
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(DELAY_ADD_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(DELAY_ADD_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(DELAY_ADD_LEARNER_MOMENTUM)),
    optstate="opt",
)
delay_add_learner = adam(
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(DELAY_ADD_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(DELAY_ADD_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(DELAY_ADD_LEARNER_MOMENTUM)),
    b2=DELAY_ADD_LEARNER_B2,
    eps=DELAY_ADD_LEARNER_EPS,
    eps_root=DELAY_ADD_LEARNER_EPS_ROOT,
    optstate="opt",
)

DELAY_ADD_STREAM_STEPS = 100_000
DELAY_ADD_TEST_STREAM_STEPS = 5_000
DELAY_ADD_ONLINE_OWN = DELAY_ADD_CARRIED | {"x", "y"} | PASS_OWN
DELAY_ADD_ONLINE_HELD_OUT_OWN = RNN_LAYER_CARRIED | {"x", "y"} | PASS_OWN
DELAY_ADD_ONLINE_TESTED_BATCH = 1
DELAY_ADD_ONLINE_TESTED_BATCHES = 1
DELAY_ADD_ONLINE_DATA_STRETCH = 1
DELAY_ADD_ONLINE_DATA_COUNT = 1
DELAY_ADD_ONLINE_DATA_SEED = 0
DELAY_ADD_ONLINE_STREAMS_VALIDATION_SEED = 2
DELAY_ADD_ONLINE_STREAMS_TEST_SEED = 1
DELAY_ADD_ONLINE_STEPS_PER_CALL = 250
DELAY_ADD_ONLINE_CALLS = 25
DELAY_ADD_ONLINE_GLOBAL_SEED = 14
DELAY_ADD_ONLINE_PARAMETER_SEED = 1
DELAY_ADD_ONLINE_LOADER_SEED = 1
DELAY_ADD_ONLINE_PREFETCH_BUFFER_SIZE = 2
DELAY_ADD_ONLINE_CHECKPOINT_EVERY = 5
DELAY_ADD_ONLINE_LOG_EVERY = 1
DELAY_ADD_ONLINE_EVALUATION_SEED = 1

delay_add_online_training = windowed_loss(
    losses=delay_add_step(
        recurrent=delay_add_tracked,
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_WINDOW,
    ),
)
delay_add_online_held_out = windowed_loss(
    losses=delay_add_step(
        recurrent=delay_add_cell,
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_WINDOW,
    ),
)
delay_add_online = baseline(
    training=delay_add_online_training,
    validation=delay_add_online_held_out,
    test=delay_add_online_held_out,
    weights=DELAY_ADD_WEIGHTS,
    train_to_reset=DELAY_ADD_NEVER_RESET,
    validation_to_reset=DELAY_ADD_NEVER_RESET,
    test_to_reset=DELAY_ADD_NEVER_RESET,
    train_own=DELAY_ADD_ONLINE_OWN,
    validation_own=DELAY_ADD_ONLINE_HELD_OUT_OWN,
    test_own=DELAY_ADD_ONLINE_HELD_OUT_OWN,
    learner=delay_add_learner,
)
delay_add_online_tested = whole_pool_test(
    example=delay_add_step(
        recurrent=delay_add_cell,
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_TEST_STREAM_STEPS,
    ),
    mapped=RNN_LAYER_CARRIED | {"x", "y"},
    batch=DELAY_ADD_ONLINE_TESTED_BATCH,
    batches=DELAY_ADD_ONLINE_TESTED_BATCHES,
    reduce=masked_mean(),
    weights=DELAY_ADD_WEIGHTS,
    to_reset=RNN_LAYER_CARRIED,
    own=DELAY_ADD_TEST_OWN,
)
delay_add_online_data = DelayAdd(
    first_delay=DELAY_ADD_FIRST,
    second_delay=DELAY_ADD_SECOND,
    stretch=DELAY_ADD_ONLINE_DATA_STRETCH,
    bits=DELAY_ADD_STREAM_STEPS,
    count=DELAY_ADD_ONLINE_DATA_COUNT,
    mask_value=LABEL_MASK,
    seed=DELAY_ADD_ONLINE_DATA_SEED,
)
delay_add_online_streams = three_streams(
    train=Examples(dataset=delay_add_online_data, names=("x", "y")),
    validation=Examples(
        dataset=replace(
            delay_add_online_data,
            seed=DELAY_ADD_ONLINE_STREAMS_VALIDATION_SEED,
        ),
        names=("x", "y"),
    ),
    test=Examples(
        dataset=replace(
            delay_add_online_data,
            seed=DELAY_ADD_ONLINE_STREAMS_TEST_SEED,
        ),
        names=("x", "y"),
    ),
    shuffle=False,
    padding=DELAY_ADD_PADDING,
)
DELAY_ADD_ONLINE = Experiment(
    program=delay_add_online,
    streams=delay_add_online_streams,
    root=DATA_ROOT,
    steps_per_call=DELAY_ADD_ONLINE_STEPS_PER_CALL,
    calls=DELAY_ADD_ONLINE_CALLS,
    global_seed=DELAY_ADD_ONLINE_GLOBAL_SEED,
    parameter_seed=DELAY_ADD_ONLINE_PARAMETER_SEED,
    loader_seed=DELAY_ADD_ONLINE_LOADER_SEED,
    prefetch_buffer_size=DELAY_ADD_ONLINE_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=DELAY_ADD_ONLINE_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=DELAY_ADD_ONLINE_LOG_EVERY,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(),
)
DELAY_ADD_ONLINE_EVALUATION = evaluated_once(
    training=DELAY_ADD_ONLINE,
    program=delay_add_online_tested,
    stream=DataStream(
        pool=Examples(
            dataset=replace(
                delay_add_online_data,
                bits=DELAY_ADD_TEST_STREAM_STEPS,
                seed=DELAY_ADD_ONLINE_EVALUATION_SEED,
            ),
            names=("x", "y"),
        ),
        prefix=TEST_PREFIX,
        shuffle=False,
        padding=DELAY_ADD_PADDING,
    ),
)
DELAY_ADD_ONLINE_TRIAL = Trial(
    training=DELAY_ADD_ONLINE,
    evaluation=DELAY_ADD_ONLINE_EVALUATION,
)

DELAY_ADD_SEQUENCE_STEPS = 100
DELAY_ADD_TRAIN_SEQUENCES = 1_000
DELAY_ADD_VALIDATION_SEQUENCES = 100
DELAY_ADD_TEST_SEQUENCES = 100
DELAY_ADD_BATCH = 10
DELAY_ADD_SEQUENCE_OWN = DELAY_ADD_ONLINE_OWN | {"starts"}
DELAY_ADD_SEQUENCE_HELD_OUT_OWN = DELAY_ADD_ONLINE_HELD_OUT_OWN | {"starts"}
DELAY_ADD_SEQUENCES_TESTED_BATCHES = 1
DELAY_ADD_SEQUENCE_VALIDATION_DATA_SEED = 2
DELAY_ADD_SEQUENCE_TEST_DATA_SEED = 1
DELAY_ADD_SEQUENCES_STEPS_PER_CALL = 70
DELAY_ADD_SEQUENCES_CALLS = 100
DELAY_ADD_SEQUENCES_GLOBAL_SEED = 14
DELAY_ADD_SEQUENCES_PARAMETER_SEED = 1
DELAY_ADD_SEQUENCES_LOADER_SEED = 1
DELAY_ADD_SEQUENCES_PREFETCH_BUFFER_SIZE = 2
DELAY_ADD_SEQUENCES_CHECKPOINT_EVERY = 25
DELAY_ADD_SEQUENCES_LOG_EVERY = 1

delay_add_sequences_training = windowed_loss(
    losses=delay_add_step(
        recurrent=delay_add_tracked.reset(
            to_reset=DELAY_ADD_CARRIED,
            prng=RESETS,
            when=Flagged(name="starts"),
        ),
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    )
    .scan(
        to_scan=frozenset({"x", "y", "starts"}),
        length=DELAY_ADD_WINDOW,
    )
    .batch(
        to_map=DELAY_ADD_CARRIED | {"x", "y", "starts"},
        size=DELAY_ADD_BATCH,
    ),
)
delay_add_sequences_held_out = windowed_loss(
    losses=delay_add_step(
        recurrent=delay_add_cell.reset(
            to_reset=RNN_LAYER_CARRIED,
            prng=RESETS,
            when=Flagged(name="starts"),
        ),
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    )
    .scan(
        to_scan=frozenset({"x", "y", "starts"}),
        length=DELAY_ADD_WINDOW,
    )
    .batch(
        to_map=RNN_LAYER_CARRIED | {"x", "y", "starts"},
        size=DELAY_ADD_BATCH,
    ),
)
delay_add_sequences = baseline(
    training=delay_add_sequences_training,
    validation=delay_add_sequences_held_out,
    test=delay_add_sequences_held_out,
    weights=DELAY_ADD_WEIGHTS,
    train_to_reset=DELAY_ADD_NEVER_RESET,
    validation_to_reset=DELAY_ADD_NEVER_RESET,
    test_to_reset=DELAY_ADD_NEVER_RESET,
    train_own=DELAY_ADD_SEQUENCE_OWN,
    validation_own=DELAY_ADD_SEQUENCE_HELD_OUT_OWN,
    test_own=DELAY_ADD_SEQUENCE_HELD_OUT_OWN,
    learner=delay_add_learner,
)
delay_add_sequences_tested = whole_pool_test(
    example=delay_add_step(
        recurrent=delay_add_cell,
        readout=delay_add_readout,
        name="x",
        target="y",
        label_mask=LABEL_MASK,
    ).scan(
        to_scan=frozenset({"x", "y"}),
        length=DELAY_ADD_SEQUENCE_STEPS,
    ),
    mapped=RNN_LAYER_CARRIED | {"x", "y"},
    batch=DELAY_ADD_TEST_SEQUENCES,
    batches=DELAY_ADD_SEQUENCES_TESTED_BATCHES,
    reduce=masked_mean(),
    weights=DELAY_ADD_WEIGHTS,
    to_reset=RNN_LAYER_CARRIED,
    own=DELAY_ADD_TEST_OWN,
)
delay_add_sequence_data = replace(
    delay_add_online_data,
    bits=DELAY_ADD_SEQUENCE_STEPS,
    count=DELAY_ADD_TRAIN_SEQUENCES,
)
delay_add_sequence_validation_data = replace(
    delay_add_sequence_data,
    count=DELAY_ADD_VALIDATION_SEQUENCES,
    seed=DELAY_ADD_SEQUENCE_VALIDATION_DATA_SEED,
)
delay_add_sequence_test_data = replace(
    delay_add_sequence_data,
    count=DELAY_ADD_TEST_SEQUENCES,
    seed=DELAY_ADD_SEQUENCE_TEST_DATA_SEED,
)
delay_add_sequence_streams = three_streams(
    train=WithStarts(
        of=Examples(dataset=delay_add_sequence_data, names=("x", "y")),
        along="x",
        name="starts",
    ),
    validation=WithStarts(
        of=Examples(dataset=delay_add_sequence_validation_data, names=("x", "y")),
        along="x",
        name="starts",
    ),
    test=WithStarts(
        of=Examples(dataset=delay_add_sequence_test_data, names=("x", "y")),
        along="x",
        name="starts",
    ),
    shuffle=True,
    padding=DELAY_ADD_PADDING,
)
DELAY_ADD_SEQUENCES = Experiment(
    program=delay_add_sequences,
    streams=delay_add_sequence_streams,
    root=DATA_ROOT,
    steps_per_call=DELAY_ADD_SEQUENCES_STEPS_PER_CALL,
    calls=DELAY_ADD_SEQUENCES_CALLS,
    global_seed=DELAY_ADD_SEQUENCES_GLOBAL_SEED,
    parameter_seed=DELAY_ADD_SEQUENCES_PARAMETER_SEED,
    loader_seed=DELAY_ADD_SEQUENCES_LOADER_SEED,
    prefetch_buffer_size=DELAY_ADD_SEQUENCES_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=DELAY_ADD_SEQUENCES_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=DELAY_ADD_SEQUENCES_LOG_EVERY,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(),
)
DELAY_ADD_SEQUENCES_EVALUATION = evaluated_once(
    training=DELAY_ADD_SEQUENCES,
    program=delay_add_sequences_tested,
    stream=DataStream(
        pool=Examples(dataset=delay_add_sequence_test_data, names=("x", "y")),
        prefix=TEST_PREFIX,
        shuffle=False,
        padding=DELAY_ADD_PADDING,
    ),
)
DELAY_ADD_SEQUENCES_TRIAL = Trial(
    training=DELAY_ADD_SEQUENCES,
    evaluation=DELAY_ADD_SEQUENCES_EVALUATION,
)

MLP_IMAGE = (1, 28, 28)
MLP_PIXELS = 28 * 28
MLP_HIDDEN = 128
MLP_CLASSES = 10
MLP_TRAIN_BATCH = 100
MLP_VALIDATION_BATCH = 100
MLP_TEST_POOL = 10_000
MLP_TEST_BATCH = 100
MLP_TEST_BATCHES = math.ceil(MLP_TEST_POOL / MLP_TEST_BATCH)
MLP_WEIGHTS = TWO_LAYER_WEIGHTS | READOUT_WEIGHTS
MLP_CARRIED = FEEDFORWARD_CARRIED
MLP_MAPPED = MLP_CARRIED | {"x", "tgt"}
MLP_OWN = MLP_MAPPED | PASS_OWN
MLP_LEARNER_LEARNING_RATE = 0.001
MLP_LEARNER_WEIGHT_DECAY = 0.0
MLP_LEARNER_MOMENTUM = 0.9
MLP_LEARNER_B2 = 0.999
MLP_LEARNER_EPS = 1e-8
MLP_LEARNER_EPS_ROOT = 0.0
MLP_TRAIN_EXAMPLES = 50_000
MLP_VALIDATION_EXAMPLES = 10_000
MLP_SPLIT_SEED = 1
MLP_BASELINE_STEPS_PER_CALL = 500
MLP_BASELINE_CALLS = 10
MLP_BASELINE_GLOBAL_SEED = 14
MLP_BASELINE_PARAMETER_SEED = 1
MLP_BASELINE_LOADER_SEED = 1
MLP_BASELINE_PREFETCH_BUFFER_SIZE = 2
MLP_BASELINE_CHECKPOINT_EVERY = 0
MLP_BASELINE_LOG_EVERY = 1

mlp_example = classifier(
    features=flat_image(
        name="x",
        image_shape=MLP_IMAGE,
        pixels=MLP_PIXELS,
    )
    >> two_layer_network(
        n_in=MLP_PIXELS,
        hidden=MLP_HIDDEN,
        act=Tanh(),
    ),
    readout=linear_readout(
        n_in=MLP_HIDDEN,
        classes=MLP_CLASSES,
    ),
    target="tgt",
    label_mask=LABEL_MASK,
)
mlp_training = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_TRAIN_BATCH,
    reduce=masked_mean(),
)
mlp_validation = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_VALIDATION_BATCH,
    reduce=masked_mean(),
)
mlp_test = batched_loss(
    example=mlp_example,
    mapped=MLP_MAPPED,
    size=MLP_TEST_BATCH,
    reduce=masked_mean(),
)
mlp_learner_sgd = sgd(
    trained=(MLP_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(MLP_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(MLP_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(MLP_LEARNER_MOMENTUM)),
    optstate="opt",
)
mlp_learner = adam(
    trained=(MLP_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(MLP_LEARNER_LEARNING_RATE)),
    weight_decay=("wd", Constant(MLP_LEARNER_WEIGHT_DECAY)),
    momentum=("mom", Constant(MLP_LEARNER_MOMENTUM)),
    b2=MLP_LEARNER_B2,
    eps=MLP_LEARNER_EPS,
    eps_root=MLP_LEARNER_EPS_ROOT,
    optstate="opt",
)
mlp_baseline = baseline(
    training=mlp_training,
    validation=mlp_validation,
    test=mlp_test,
    weights=MLP_WEIGHTS,
    train_to_reset=MLP_CARRIED,
    validation_to_reset=MLP_CARRIED,
    test_to_reset=MLP_CARRIED,
    train_own=MLP_OWN,
    validation_own=MLP_OWN,
    test_own=MLP_OWN,
    learner=mlp_learner,
)
mlp_evaluated = whole_pool_test(
    example=mlp_example,
    mapped=MLP_MAPPED,
    batch=MLP_TEST_BATCH,
    batches=MLP_TEST_BATCHES,
    reduce=masked_mean(),
    weights=MLP_WEIGHTS,
    to_reset=MLP_CARRIED,
    own=MLP_OWN,
)
mlp_train_data = Mnist(
    train=True,
    pixels=MNIST_NORMALIZED,
    cut=Whole(),
    spurious_pixel=False,
)
mlp_train_stream, mlp_validation_stream, mlp_test_stream = image_file_streams(
    dataset=mlp_train_data,
    names=("x", "tgt"),
    sizes=(MLP_TRAIN_EXAMPLES, MLP_VALIDATION_EXAMPLES),
    test_size=MLP_TEST_POOL,
    seed=MLP_SPLIT_SEED,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
)
MLP_BASELINE = Experiment(
    program=mlp_baseline,
    streams=(mlp_train_stream, mlp_validation_stream, mlp_test_stream),
    root=DATA_ROOT,
    steps_per_call=MLP_BASELINE_STEPS_PER_CALL,
    calls=MLP_BASELINE_CALLS,
    global_seed=MLP_BASELINE_GLOBAL_SEED,
    parameter_seed=MLP_BASELINE_PARAMETER_SEED,
    loader_seed=MLP_BASELINE_LOADER_SEED,
    prefetch_buffer_size=MLP_BASELINE_PREFETCH_BUFFER_SIZE,
    must_stay_finite=frozenset({TRAIN_LOSS}),
    checkpoint_every=MLP_BASELINE_CHECKPOINT_EVERY,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=MLP_BASELINE_LOG_EVERY,
    log_title="mlp_baseline",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(),
)
MLP_BASELINE_EVALUATION = evaluated_once(
    training=MLP_BASELINE,
    program=mlp_evaluated,
    stream=mlp_test_stream,
)
MLP_BASELINE_TRIAL = Trial(
    training=MLP_BASELINE,
    evaluation=MLP_BASELINE_EVALUATION,
)
