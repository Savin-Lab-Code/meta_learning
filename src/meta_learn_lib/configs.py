import math
from collections.abc import Mapping
from dataclasses import replace
import jax

from .choices.activations import Relu, Softmax, Tanh, activation
from .choices.clips import HardClip
from .choices.cuts import Patches, Whole
from .choices.initializers import Constant, LecunNormal, Zeros
from .choices.momenta import AdamMoments
from .choices.norms import GroupNorm, NoNorm
from .choices.priors import GaussianPrior
from .choices.products import Relative
from .choices.reductions import PerExample
from .choices.starters import Fresh, Start, Stored
from .choices.step_changes import Damped, Mixed
from .choices.summaries import L2, Values
from .data.constants import MNIST_MEAN, MNIST_STD
from .data.datasets import (
    DelayAdd,
    Everywhere,
    Grid,
    Inside,
    Mnist,
    Normalize,
    OnGrid,
    Outside,
    PriorDraws,
    Quantile,
    Raw,
    Region,
    Sos,
)
from .data.feed import Feed
from .data.pools import Examples, Part, Pool, Split, WithStarts
from .environment.when import Always, Flagged
from .language.layout import layout
from .language.term import Term
from .library.feedback import memory_scan
from .library.layers import (
    bias,
    conv2d,
    conv_transpose2d,
    gaussian_sample,
    influence_observed,
    linear,
    lstm,
    norm,
    observed,
    rnn,
    source,
    weighted,
)
from .library.learning_rules import changed, finite_difference, rtrl
from .library.losses import (
    cross_entropy,
    cross_entropy_with_integer_labels,
    kl_gaussian,
    log_labeled_mean,
    masked_mean,
    squared_error,
)
from .library.optimizers import adam, exponentiated_gradient_descent, gradient_logged, projected, sgd
from .library.reparametrizations import gradient_clip
from .library.validation import validation
from .library.wiring import add, copy, drop, fst, halves, identity, interpolate, last, log, paired, reshape, seed
from .runner.logs import Hdf5Log, MatplotlibLog
from .runner.disentanglement import GaussianTotalCorrelation, Modularity, MutualInformationGap
from .runner.reports import (
    DisentanglementReporter,
    GridDeformationReporter,
    GridReporter,
    ImageReporter,
    LabelledGridReporter,
    PlotReporter,
    UmapReporter,
)
from .runner.run import Experiment, Sampler, Trial
from .utility.util import prefixed

LABEL_MASK = -1.0
UNLABELED_MASK = -100.0
DATA_ROOT = "/scratch/wlp9800/datasets/data"
LOG_ROOT = "/scratch/wlp9800/offline_logs"
CHECKPOINT_ROOT = "/scratch/wlp9800/datasets/checkpoints"


def batched_loss[X, Y](
    example: Term[X, Y],
    mapped: frozenset[str],
    size: int,
    reduce: Term[Y, jax.Array],
) -> Term[X, jax.Array]:
    return example.batch(to_map=mapped, size=size) >> reduce >> log("loss")


def held_out_pass[X, Y](
    body: Term[X, Y],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    prng: str,
    own: frozenset[str],
    prefix: str,
) -> Term[X, Y]:
    return validation(
        body=body,
        trained=trained,
        to_reset=to_reset,
        prng=prng,
    ).rename(
        prefixed(
            names=own,
            prefix=prefix,
        )
    )


def pooled_pass[X, Y](
    body: Term[X, Y],
    batches: int,
    reduce: Term[Y, jax.Array],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    prng: str,
    own: frozenset[str],
    prefix: str,
) -> Term[X, jax.Array]:
    return (
        validation(
            body=body,
            trained=trained,
            to_reset=to_reset,
            prng=prng,
        ).scan(
            to_scan=frozenset(layout(body)),
            length=batches,
        )
        >> reduce
        >> log("loss")
    ).rename(
        prefixed(
            names=own,
            prefix=prefix,
        )
    )


def train_validation_test(
    train_and_validation: Pool,
    test: Pool,
    sizes: tuple[int, int],
    test_size: int,
    seed: int,
    padding: Mapping[str, float],
) -> tuple[Feed, ...]:
    cut_in_two = Split(
        of=train_and_validation,
        sizes=sizes,
        seed=seed,
    )
    cut_to_size = Split(
        of=test,
        sizes=(test_size,),
        seed=seed,
    )
    return (
        Feed(
            pool=Part(split=cut_in_two, number=0),
            prefix="train_",
            shuffle=True,
            padding=padding,
        ),
        Feed(
            pool=Part(split=cut_in_two, number=1),
            prefix="val_",
            shuffle=True,
            padding=padding,
        ),
        Feed(
            pool=Part(split=cut_to_size, number=0),
            prefix="test_",
            shuffle=True,
            padding=padding,
        ),
    )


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
RNN32_WEIGHTS = frozenset({"W", "U", "b", "V", "c"})
RNN32_MAPPED = frozenset({"x", "tgt", "h"})
RNN32_CARRIED = frozenset({"h"})
RNN32_OWN = RNN32_MAPPED | {"loss", "resets", "clip"}
RNN32_META_TARGETS = frozenset({"lr"})

rnn32_cell = rnn(
    n_in=RNN32_COLUMNS,
    n=RNN32_HIDDEN,
    act=Tanh(),
    w_rec="W",
    w_in="U",
    offset="b",
    normalization=("ln", NoNorm()),
    time_constant=("alpha", Constant(1.0)),
    hidden=("h", Zeros(), Stored()),
)
rnn32_readout = linear(
    n_in=RNN32_HIDDEN,
    n=RNN32_CLASSES,
    weights=("V", LecunNormal()),
) >> bias(
    shape=(RNN32_CLASSES,),
    offset=("c", Zeros()),
)
rnn32_hidden_states = (
    source(
        name="x",
        shape=(1, 1, RNN32_COLUMNS),
    )
    >> reshape((RNN32_COLUMNS,))
    >> rnn32_cell
).scan(
    to_scan=frozenset({"x"}),
    length=RNN32_ROWS,
)
rnn32_logits = rnn32_hidden_states >> last() >> rnn32_readout
rnn32_example = paired(
    main=rnn32_logits,
    other=source(name="tgt", shape=()),
) >> cross_entropy_with_integer_labels(
    mask_value=LABEL_MASK,
    reduction=PerExample(),
)
rnn32_training = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TRAIN_BATCH,
    reduce=masked_mean(),
)
rnn32_validation = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_VALIDATION_BATCH,
    reduce=masked_mean(),
)
rnn32_test = batched_loss(
    example=rnn32_example,
    mapped=RNN32_MAPPED,
    size=RNN32_TEST_BATCH,
    reduce=masked_mean(),
)
rnn32_inner = sgd(
    trained=(RNN32_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
rnn32_train_step = (
    rnn32_training.reparam(
        gradient_clip(
            names=RNN32_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    )
    >> seed()
).learn(rnn32_inner)
rnn32_tracked = (
    rnn32_train_step.gradient(
        finite_difference(
            rule=changed(
                rule=rtrl(
                    targets=RNN32_META_TARGETS,
                    states=rnn32_inner.state,
                    influence="influence_of_lr",
                ),
                changes=(
                    Damped(mu=1e-4),
                    Mixed(beta=0.01),
                ),
            ),
            epsilon=1e-3,
            step=Relative(),
        )
    )
    .reset(
        to_reset=RNN32_CARRIED,
        prng="resets",
        when=Always(),
    )
    .rename(
        prefixed(
            names=RNN32_OWN,
            prefix="train_",
        )
    )
)
rnn32_held_out = held_out_pass(
    body=rnn32_validation.reparam(
        gradient_clip(
            names=RNN32_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    ),
    trained=(RNN32_WEIGHTS, Fresh()),
    to_reset=RNN32_CARRIED,
    prng="resets",
    own=RNN32_OWN,
    prefix="val_",
)
rnn32_tested = held_out_pass(
    body=rnn32_test,
    trained=(RNN32_WEIGHTS, Fresh()),
    to_reset=RNN32_CARRIED,
    prng="resets",
    own=RNN32_OWN,
    prefix="test_",
)
rnn32_evaluated = pooled_pass(
    body=rnn32_example.batch(
        to_map=RNN32_MAPPED,
        size=RNN32_TEST_BATCH,
    ),
    batches=RNN32_TEST_BATCHES,
    reduce=masked_mean(),
    trained=(RNN32_WEIGHTS, Fresh()),
    to_reset=RNN32_CARRIED,
    prng="resets",
    own=RNN32_OWN,
    prefix="test_",
)
rnn32_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(RNN32_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.0001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.95)),
            b2=0.9999,
            eps=1e-8,
            eps_root=0.0,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=RNN32_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_rnn32 = (
    rnn32_tested
    >> drop()
    >> observed(
        names=RNN32_META_TARGETS,
        logs=(("hyperparameter", Values()),),
    )
    >> rnn32_tracked
    >> influence_observed(
        influence="influence_of_lr",
        targets=RNN32_META_TARGETS,
        logs=(("influence_norm", L2()),),
    )
    >> rnn32_held_out
    >> seed()
).learn(rnn32_meta)
rnn32_train_data = Mnist(
    train=True,
    pixels=Normalize(mean=MNIST_MEAN, std=MNIST_STD),
    cut=Patches(height=1, width=RNN32_COLUMNS),
    spurious_pixel=False,
)
rnn32_train_feed, rnn32_validation_feed, rnn32_test_feed = train_validation_test(
    train_and_validation=Examples(dataset=rnn32_train_data, names=("x", "tgt")),
    test=Examples(dataset=replace(rnn32_train_data, train=False), names=("x", "tgt")),
    sizes=(50_000, 10_000),
    test_size=RNN32_TEST_POOL,
    seed=1,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
)
rnn32_beliefs = held_out_pass(
    body=(
        (
            rnn32_hidden_states
            >> rnn32_readout.batch(
                to_map=frozenset(),
                size=RNN32_ROWS,
            )
            >> activation(Softmax())
        ).batch(
            to_map=frozenset({"x", "h"}),
            size=RNN32_TRACE_SAMPLES,
        )
        >> log("prediction")
        >> drop()
    ),
    trained=(RNN32_WEIGHTS, Fresh()),
    to_reset=RNN32_CARRIED,
    prng="resets",
    own=frozenset({"x", "h", "prediction", "resets"}),
    prefix="trace_",
)
rnn32_trace_sampler = Sampler(
    program=rnn32_beliefs,
    feeds=(
        Feed(
            pool=Part(
                split=Split(
                    of=Examples(dataset=rnn32_train_data, names=("x", "tgt")),
                    sizes=(RNN32_TRACE_SAMPLES,),
                    seed=0,
                ),
                number=0,
            ),
            prefix="trace_",
            shuffle=False,
            padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
        ),
    ),
    every=1,
    new_draws_each_time=True,
    reporter=PlotReporter(
        title="rnn_predictions",
        log="trace_prediction",
        x_label="row read",
        y_label="probability",
        line_names=tuple(str(digit) for digit in range(RNN32_CLASSES)),
    ),
)
OHO_RNN32 = Experiment(
    program=oho_rnn32,
    feeds=(rnn32_train_feed, rnn32_validation_feed, rnn32_test_feed),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=100,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    must_stay_finite=frozenset({"train_loss"}),
    checkpoint_every=25,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(rnn32_trace_sampler,),
)
OHO_RNN32_EVALUATION = replace(
    OHO_RNN32,
    program=rnn32_evaluated,
    feeds=(rnn32_test_feed,),
    steps_per_call=1,
    calls=1,
    must_stay_finite=frozenset({"test_loss"}),
    checkpoint_every=0,
    samplers=(),
)
OHO_RNN32_TRIAL = Trial(
    training=OHO_RNN32,
    evaluation=OHO_RNN32_EVALUATION,
)

VAE_LATENT = 2
VAE_PRIOR = GaussianPrior(mu=0.0, log_var=0.0)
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
VAE_MAPPED = frozenset({"image", "noise"})
VAE_CARRIED = frozenset[str]()
VAE_OWN = VAE_MAPPED | {"loss", "reconstruction", "kl", "resets"}
VAE_META_TARGETS = frozenset({"beta", "lr", "wd"})
VAE_HELD_OUT_OWN = VAE_OWN | {"beta"}
VAE_WEIGHTS = frozenset(
    {
        "encoder_conv1",
        "encoder_norm1",
        "encoder_conv2",
        "encoder_norm2",
        "encoder_conv3",
        "encoder_norm3",
        "encoder_out",
        "encoder_out_bias",
        "decoder_proj",
        "decoder_proj_bias",
        "decoder_convT1",
        "decoder_norm1",
        "decoder_convT2",
        "decoder_norm2",
        "decoder_convT3",
    }
)

vae_encoder = (
    conv2d(c_in=1, c_out=32, kernel_size=3, stride=2, padding=1, use_bias=True, weights="encoder_conv1")
    >> norm(n=32, layer=("encoder_norm1", GroupNorm(groups=8, epsilon=1e-5, channelwise_affine=True)))
    >> activation(Relu())
    >> conv2d(c_in=32, c_out=64, kernel_size=3, stride=2, padding=1, use_bias=True, weights="encoder_conv2")
    >> norm(n=64, layer=("encoder_norm2", GroupNorm(groups=16, epsilon=1e-5, channelwise_affine=True)))
    >> activation(Relu())
    >> conv2d(c_in=64, c_out=128, kernel_size=3, stride=2, padding=1, use_bias=True, weights="encoder_conv3")
    >> norm(n=128, layer=("encoder_norm3", GroupNorm(groups=32, epsilon=1e-5, channelwise_affine=True)))
    >> activation(Relu())
    >> reshape((-1,))
    >> linear(n_in=128 * 4 * 4, n=2 * VAE_LATENT, weights=("encoder_out", LecunNormal()))
    >> bias(shape=(2 * VAE_LATENT,), offset=("encoder_out_bias", Zeros()))
)
vae_decoder = (
    linear(n_in=VAE_LATENT, n=128 * 4 * 4, weights=("decoder_proj", LecunNormal()))
    >> bias(shape=(128 * 4 * 4,), offset=("decoder_proj_bias", Zeros()))
    >> reshape((128, 4, 4))
    >> conv_transpose2d(
        c_in=128,
        c_out=64,
        kernel_size=3,
        stride=2,
        padding=1,
        output_padding=0,
        use_bias=True,
        weights="decoder_convT1",
    )
    >> norm(n=64, layer=("decoder_norm1", GroupNorm(groups=16, epsilon=1e-5, channelwise_affine=True)))
    >> activation(Relu())
    >> conv_transpose2d(
        c_in=64,
        c_out=32,
        kernel_size=3,
        stride=2,
        padding=1,
        output_padding=1,
        use_bias=True,
        weights="decoder_convT2",
    )
    >> norm(n=32, layer=("decoder_norm2", GroupNorm(groups=8, epsilon=1e-5, channelwise_affine=True)))
    >> activation(Relu())
    >> conv_transpose2d(
        c_in=32,
        c_out=1,
        kernel_size=3,
        stride=2,
        padding=1,
        output_padding=1,
        use_bias=True,
        weights="decoder_convT3",
    )
)
vae_image = source(name="image", shape=(1, 28, 28))
vae_reconstruction = paired(
    main=gaussian_sample("noise") >> vae_decoder,
    other=vae_image,
) >> squared_error(
    mask_value=UNLABELED_MASK,
    reduction=PerExample(),
)
vae_divergence = paired(
    main=identity(),
    other=vae_image,
) >> kl_gaussian(
    prior=VAE_PRIOR,
    mask_value=UNLABELED_MASK,
    reduction=PerExample(),
)
vae_example = vae_image >> vae_encoder >> halves() >> copy() >> (vae_reconstruction @ vae_divergence)
vae_elbo = (
    (masked_mean() >> log("reconstruction"))
    @ (masked_mean() >> log("kl") >> weighted(("beta", Constant(1.0))))
) >> add()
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
vae_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.0003)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
vae_train_step = (
    (vae_training >> seed())
    .learn(vae_learner)
    .rename(
        prefixed(
            names=VAE_OWN,
            prefix="train_",
        )
    )
)
vae_held_out = held_out_pass(
    body=vae_validation,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_OWN,
    prefix="val_",
)
vae_tested = held_out_pass(
    body=vae_test,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_OWN,
    prefix="test_",
)
vae_evaluated = pooled_pass(
    body=vae_example.batch(
        to_map=VAE_MAPPED,
        size=VAE_TEST_BATCH,
    ),
    batches=VAE_TEST_BATCHES,
    reduce=vae_elbo,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_OWN,
    prefix="test_",
)
vae_baseline = vae_tested >> drop() >> vae_train_step >> vae_held_out >> drop()
vae_train_data = Mnist(
    train=True,
    pixels=Normalize(mean=MNIST_MEAN, std=MNIST_STD),
    cut=Whole(),
    spurious_pixel=False,
)
vae_train_feed, vae_validation_feed, vae_test_feed = train_validation_test(
    train_and_validation=Examples(dataset=vae_train_data, names=("image", "label")),
    test=Examples(dataset=replace(vae_train_data, train=False), names=("image", "label")),
    sizes=(50_000, 10_000),
    test_size=VAE_TEST_POOL,
    seed=1,
    padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
)
vae_prior_decode = (
    source(
        name="z",
        shape=(VAE_LATENT,),
    )
    >> vae_decoder
)
vae_prior_samples = held_out_pass(
    body=(
        vae_prior_decode.batch(
            to_map=frozenset({"z"}),
            size=VAE_PRIOR_SAMPLES,
        )
        >> log("prediction")
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"z", "prediction", "resets"}),
    prefix="prior_",
)
vae_prior_sampler = Sampler(
    program=vae_prior_samples,
    feeds=(
        Feed(
            pool=Examples(
                dataset=PriorDraws(
                    prior=VAE_PRIOR,
                    shape=(VAE_LATENT,),
                    count=VAE_PRIOR_SAMPLES,
                    seed=0,
                ),
                names=("z",),
            ),
            prefix="prior_",
            shuffle=False,
            padding={"z": UNLABELED_MASK},
        ),
    ),
    every=10,
    new_draws_each_time=True,
    reporter=ImageReporter(
        title="vae_samples",
        log="prior_prediction",
        pixels=vae_train_data.pixels,
    ),
)
vae_latent_mean = vae_encoder >> halves() >> fst()
vae_labelled_code = paired(
    main=vae_image >> vae_latent_mean,
    other=source(name="label", shape=()),
)
vae_latent_points = held_out_pass(
    body=(
        vae_labelled_code.batch(
            to_map=frozenset({"image", "label"}),
            size=VAE_LATENT_SAMPLES,
        )
        >> (log("prediction") @ log("label"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"image", "label", "prediction", "resets"}),
    prefix="latent_",
)


def vae_latent_sampler(pool: Pool, title: str) -> Sampler:
    return Sampler(
        program=vae_latent_points,
        feeds=(
            Feed(
                pool=Part(
                    split=Split(
                        of=pool,
                        sizes=(VAE_LATENT_SAMPLES,),
                        seed=42,
                    ),
                    number=0,
                ),
                prefix="latent_",
                shuffle=False,
                padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
            ),
        ),
        every=10,
        new_draws_each_time=False,
        reporter=UmapReporter(
            title=title,
            points="latent_prediction",
            labels="latent_label",
        ),
    )


vae_train_latent_sampler = vae_latent_sampler(
    pool=vae_train_feed.pool,
    title="train_vae_latent",
)
vae_validation_latent_sampler = vae_latent_sampler(
    pool=vae_validation_feed.pool,
    title="val_vae_latent",
)
vae_test_latent_sampler = vae_latent_sampler(
    pool=vae_test_feed.pool,
    title="test_vae_latent",
)
vae_latent_grid = held_out_pass(
    body=(
        paired(
            main=source(name="z", shape=(VAE_LATENT,)) >> vae_decoder,
            other=source(name="z", shape=(VAE_LATENT,)),
        ).batch(
            to_map=frozenset({"z"}),
            size=VAE_GRID_PER_AXIS**VAE_LATENT,
        )
        >> (log("prediction") @ log("point"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"z", "prediction", "point", "resets"}),
    prefix="grid_",
)
vae_grid_sampler = Sampler(
    program=vae_latent_grid,
    feeds=(
        Feed(
            pool=Examples(
                dataset=Grid(
                    dimensions=VAE_LATENT,
                    low=0.05,
                    high=0.95,
                    per_axis=VAE_GRID_PER_AXIS,
                    spacing=Quantile(prior=VAE_PRIOR),
                ),
                names=("z",),
            ),
            prefix="grid_",
            shuffle=False,
            padding={"z": UNLABELED_MASK},
        ),
    ),
    every=10,
    new_draws_each_time=False,
    reporter=LabelledGridReporter(
        title="vae_grid",
        images="grid_prediction",
        points="grid_point",
        rows=VAE_GRID_PER_AXIS,
        columns=VAE_GRID_PER_AXIS,
        row_label="z0",
        column_label="z1",
        pixels=vae_train_data.pixels,
    ),
)
vae_interpolation = held_out_pass(
    body=(
        (
            paired(
                main=(vae_image >> vae_latent_mean).rename(
                    prefixed(
                        names=frozenset({"image"}),
                        prefix="from_",
                    )
                ),
                other=(vae_image >> vae_latent_mean).rename(
                    prefixed(
                        names=frozenset({"image"}),
                        prefix="to_",
                    )
                ),
            )
            >> interpolate(steps=VAE_INTERPOLATION_STEPS)
            >> vae_decoder.batch(
                to_map=frozenset(),
                size=VAE_INTERPOLATION_STEPS,
            )
        ).batch(
            to_map=frozenset({"from_image", "to_image"}),
            size=VAE_INTERPOLATION_PAIRS,
        )
        >> log("prediction")
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"from_image", "to_image", "prediction", "resets"}),
    prefix="interp_",
)
vae_interpolation_ends = Split(
    of=Examples(dataset=vae_train_data, names=("image", "label")),
    sizes=(VAE_INTERPOLATION_PAIRS, VAE_INTERPOLATION_PAIRS),
    seed=42,
)
vae_interpolation_sampler = Sampler(
    program=vae_interpolation,
    feeds=(
        Feed(
            pool=Part(split=vae_interpolation_ends, number=0),
            prefix="interp_from_",
            shuffle=False,
            padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
        ),
        Feed(
            pool=Part(split=vae_interpolation_ends, number=1),
            prefix="interp_to_",
            shuffle=False,
            padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
        ),
    ),
    every=10,
    new_draws_each_time=False,
    reporter=GridReporter(
        title="vae_interp",
        images="interp_prediction",
        rows=1,
        columns=VAE_INTERPOLATION_STEPS,
        pixels=vae_train_data.pixels,
    ),
)
vae_disentanglement_codes = held_out_pass(
    body=(
        vae_labelled_code.batch(
            to_map=frozenset({"image", "label"}),
            size=VAE_DISENTANGLEMENT_SAMPLES,
        )
        >> (log("prediction") @ log("label"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"image", "label", "prediction", "resets"}),
    prefix="codes_",
)


def vae_disentanglement_sampler(pool: Pool, title: str) -> Sampler:
    return Sampler(
        program=vae_disentanglement_codes,
        feeds=(
            Feed(
                pool=Part(
                    split=Split(
                        of=pool,
                        sizes=(VAE_DISENTANGLEMENT_SAMPLES,),
                        seed=42,
                    ),
                    number=0,
                ),
                prefix="codes_",
                shuffle=False,
                padding={"image": UNLABELED_MASK, "label": LABEL_MASK},
            ),
        ),
        every=10,
        new_draws_each_time=False,
        reporter=DisentanglementReporter(
            title=title,
            points="codes_prediction",
            factors="codes_label",
            metrics={"tc": GaussianTotalCorrelation()},
        ),
    )


vae_train_disentanglement_sampler = vae_disentanglement_sampler(
    pool=vae_train_feed.pool,
    title="train_disentanglement",
)
vae_validation_disentanglement_sampler = vae_disentanglement_sampler(
    pool=vae_validation_feed.pool,
    title="val_disentanglement",
)
vae_test_disentanglement_sampler = vae_disentanglement_sampler(
    pool=vae_test_feed.pool,
    title="test_disentanglement",
)
VAE_BASELINE = Experiment(
    program=vae_baseline,
    feeds=(vae_train_feed, vae_validation_feed, vae_test_feed),
    root=DATA_ROOT,
    steps_per_call=50,
    calls=2_000,
    global_seed=42,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    must_stay_finite=frozenset({"train_loss"}),
    checkpoint_every=100,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="vae_baseline",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(
        vae_prior_sampler,
        vae_train_latent_sampler,
        vae_validation_latent_sampler,
        vae_test_latent_sampler,
        vae_grid_sampler,
        vae_interpolation_sampler,
        vae_train_disentanglement_sampler,
        vae_validation_disentanglement_sampler,
        vae_test_disentanglement_sampler,
    ),
)
VAE_BASELINE_EVALUATION = replace(
    VAE_BASELINE,
    program=vae_evaluated,
    feeds=(vae_test_feed,),
    steps_per_call=1,
    calls=1,
    must_stay_finite=frozenset({"test_loss"}),
    checkpoint_every=0,
    samplers=(),
)
VAE_BASELINE_TRIAL = Trial(
    training=VAE_BASELINE,
    evaluation=VAE_BASELINE_EVALUATION,
)

vae_oho_elbo = (
    (masked_mean() >> log("reconstruction"))
    @ (masked_mean() >> log("kl") >> weighted(("beta", Constant(0.00001))))
) >> add()
vae_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.00001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
vae_oho_train_step = (
    batched_loss(
        example=vae_example,
        mapped=VAE_MAPPED,
        size=VAE_TRAIN_BATCH,
        reduce=vae_oho_elbo,
    )
    >> seed()
).learn(vae_oho_inner)
vae_oho_tracked = vae_oho_train_step.gradient(
    finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=vae_oho_inner.state,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=1e-3),
                Mixed(beta=0.1),
            ),
        ),
        epsilon=1e-3,
        step=Relative(),
    )
).rename(
    prefixed(
        names=VAE_OWN,
        prefix="train_",
    )
)
vae_oho_held_out = held_out_pass(
    body=vae_validation,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_HELD_OUT_OWN,
    prefix="val_",
)
vae_oho_tested = held_out_pass(
    body=vae_test,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_HELD_OUT_OWN,
    prefix="test_",
)
vae_oho_evaluated = pooled_pass(
    body=vae_example.batch(
        to_map=VAE_MAPPED,
        size=VAE_TEST_BATCH,
    ),
    batches=VAE_TEST_BATCHES,
    reduce=vae_elbo,
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=VAE_HELD_OUT_OWN,
    prefix="test_",
)
vae_meta = projected(
    opt=gradient_logged(
        opt=exponentiated_gradient_descent(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.9)),
            momentum_kind=AdamMoments(
                b2=0.999,
                eps=1e-8,
                eps_root=0.0,
            ),
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_vae = (
    vae_oho_tested
    >> drop()
    >> observed(
        names=VAE_META_TARGETS,
        logs=(("hyperparameter", Values()),),
    )
    >> vae_oho_tracked
    >> influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    )
    >> vae_oho_held_out
    >> seed()
).learn(vae_meta)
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
SOS_HOLE = Region(x_low=6.0, x_high=22.0, y_low=6.0, y_high=22.0)
SOS_WHOLE = Region(x_low=0.0, x_high=28.0, y_low=0.0, y_high=28.0)
SOS_PADDING = {"image": UNLABELED_MASK, "label": LABEL_MASK}
SOS_PRIOR_SAMPLES = 16
SOS_GRID_PER_AXIS = 10

sos_train_data = Sos(
    grid_size=SOS_GRID_SIZE,
    sigma_x=1.0,
    sigma_y=1.0,
    centers=Outside(region=SOS_HOLE, count=50_000),
    seed=0,
)
sos_validation_data = replace(
    sos_train_data,
    centers=Inside(region=SOS_HOLE, count=10_000),
    seed=1,
)
sos_test_data = replace(
    sos_train_data,
    centers=Everywhere(count=VAE_TEST_POOL),
    seed=2,
)
sos_train_feed = Feed(
    pool=Examples(dataset=sos_train_data, names=("image", "label")),
    prefix="train_",
    shuffle=True,
    padding=SOS_PADDING,
)
sos_validation_feed = Feed(
    pool=Examples(dataset=sos_validation_data, names=("image", "label")),
    prefix="val_",
    shuffle=True,
    padding=SOS_PADDING,
)
sos_test_feed = Feed(
    pool=Examples(dataset=sos_test_data, names=("image", "label")),
    prefix="test_",
    shuffle=True,
    padding=SOS_PADDING,
)
sos_labelled_code = paired(
    main=vae_image >> vae_latent_mean,
    other=source(name="label", shape=(2,)),
)
sos_prior_samples = held_out_pass(
    body=(
        vae_prior_decode.batch(
            to_map=frozenset({"z"}),
            size=SOS_PRIOR_SAMPLES,
        )
        >> log("prediction")
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"z", "prediction", "resets"}),
    prefix="prior_",
)
sos_prior_sampler = Sampler(
    program=sos_prior_samples,
    feeds=(
        Feed(
            pool=Examples(
                dataset=PriorDraws(
                    prior=VAE_PRIOR,
                    shape=(VAE_LATENT,),
                    count=SOS_PRIOR_SAMPLES,
                    seed=0,
                ),
                names=("z",),
            ),
            prefix="prior_",
            shuffle=False,
            padding={"z": UNLABELED_MASK},
        ),
    ),
    every=10,
    new_draws_each_time=True,
    reporter=ImageReporter(
        title="vae_samples",
        log="prior_prediction",
        pixels=Raw(),
    ),
)
sos_latent_points = held_out_pass(
    body=(
        sos_labelled_code.batch(
            to_map=frozenset({"image", "label"}),
            size=VAE_LATENT_SAMPLES,
        )
        >> (log("prediction") @ log("label"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"image", "label", "prediction", "resets"}),
    prefix="latent_",
)


def sos_latent_sampler(dataset: Sos, title: str) -> Sampler:
    return Sampler(
        program=sos_latent_points,
        feeds=(
            Feed(
                pool=Part(
                    split=Split(
                        of=Examples(dataset=dataset, names=("image", "label")),
                        sizes=(VAE_LATENT_SAMPLES,),
                        seed=42,
                    ),
                    number=0,
                ),
                prefix="latent_",
                shuffle=False,
                padding=SOS_PADDING,
            ),
        ),
        every=10,
        new_draws_each_time=False,
        reporter=UmapReporter(
            title=title,
            points="latent_prediction",
            labels="latent_label",
        ),
    )


sos_train_latent_sampler = sos_latent_sampler(
    dataset=sos_train_data,
    title="train_vae_latent",
)
sos_validation_latent_sampler = sos_latent_sampler(
    dataset=sos_validation_data,
    title="val_vae_latent",
)
sos_test_latent_sampler = sos_latent_sampler(
    dataset=sos_test_data,
    title="test_vae_latent",
)
sos_deformation_points = held_out_pass(
    body=(
        sos_labelled_code.batch(
            to_map=frozenset({"image", "label"}),
            size=SOS_GRID_PER_AXIS**2,
        )
        >> (log("prediction") @ log("label"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"image", "label", "prediction", "resets"}),
    prefix="deform_",
)
sos_deformation_sampler = Sampler(
    program=sos_deformation_points,
    feeds=(
        Feed(
            pool=Examples(
                dataset=replace(
                    sos_train_data,
                    centers=OnGrid(region=SOS_WHOLE, per_axis=SOS_GRID_PER_AXIS),
                ),
                names=("image", "label"),
            ),
            prefix="deform_",
            shuffle=False,
            padding=SOS_PADDING,
        ),
    ),
    every=10,
    new_draws_each_time=False,
    reporter=GridDeformationReporter(
        title="vae_latent_grid",
        points="deform_prediction",
        labels="deform_label",
        per_axis=SOS_GRID_PER_AXIS,
        x_label="z0",
        y_label="z1",
        label_names=("cx", "cy"),
    ),
)
sos_disentanglement_codes = held_out_pass(
    body=(
        sos_labelled_code.batch(
            to_map=frozenset({"image", "label"}),
            size=VAE_DISENTANGLEMENT_SAMPLES,
        )
        >> (log("prediction") @ log("label"))
        >> drop()
    ),
    trained=(VAE_WEIGHTS, Fresh()),
    to_reset=VAE_CARRIED,
    prng="resets",
    own=frozenset({"image", "label", "prediction", "resets"}),
    prefix="codes_",
)


def sos_disentanglement_sampler(dataset: Sos, title: str) -> Sampler:
    return Sampler(
        program=sos_disentanglement_codes,
        feeds=(
            Feed(
                pool=Part(
                    split=Split(
                        of=Examples(dataset=dataset, names=("image", "label")),
                        sizes=(VAE_DISENTANGLEMENT_SAMPLES,),
                        seed=42,
                    ),
                    number=0,
                ),
                prefix="codes_",
                shuffle=False,
                padding=SOS_PADDING,
            ),
        ),
        every=10,
        new_draws_each_time=False,
        reporter=DisentanglementReporter(
            title=title,
            points="codes_prediction",
            factors="codes_label",
            metrics={
                "mig": MutualInformationGap(bins=20),
                "modularity": Modularity(bins=20),
                "tc": GaussianTotalCorrelation(),
            },
        ),
    )


sos_train_disentanglement_sampler = sos_disentanglement_sampler(
    dataset=sos_train_data,
    title="train_disentanglement",
)
sos_validation_disentanglement_sampler = sos_disentanglement_sampler(
    dataset=sos_validation_data,
    title="val_disentanglement",
)
sos_test_disentanglement_sampler = sos_disentanglement_sampler(
    dataset=sos_test_data,
    title="test_disentanglement",
)
sos_grid_sampler = replace(
    vae_grid_sampler,
    reporter=replace(vae_grid_sampler.reporter, pixels=Raw()),
)
sos_interpolation_ends = Split(
    of=Examples(dataset=sos_train_data, names=("image", "label")),
    sizes=(VAE_INTERPOLATION_PAIRS, VAE_INTERPOLATION_PAIRS),
    seed=42,
)
sos_interpolation_sampler = replace(
    vae_interpolation_sampler,
    feeds=(
        Feed(
            pool=Part(split=sos_interpolation_ends, number=0),
            prefix="interp_from_",
            shuffle=False,
            padding=SOS_PADDING,
        ),
        Feed(
            pool=Part(split=sos_interpolation_ends, number=1),
            prefix="interp_to_",
            shuffle=False,
            padding=SOS_PADDING,
        ),
    ),
    reporter=replace(vae_interpolation_sampler.reporter, pixels=Raw()),
)
sos_learner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.1)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
sos_train_step = (
    (
        vae_training.reparam(
            gradient_clip(
                names=VAE_WEIGHTS,
                kind=HardClip(1.0),
                memory="clip",
            )
        )
        >> seed()
    )
    .learn(sos_learner)
    .rename(
        prefixed(
            names=VAE_OWN | {"clip"},
            prefix="train_",
        )
    )
)
sos_baseline = vae_tested >> drop() >> sos_train_step >> vae_held_out >> drop()
SOS_BASELINE = replace(
    VAE_BASELINE,
    program=sos_baseline,
    feeds=(sos_train_feed, sos_validation_feed, sos_test_feed),
    calls=1_000,
    log_title="sos_baseline",
    samplers=(
        sos_prior_sampler,
        sos_train_latent_sampler,
        sos_validation_latent_sampler,
        sos_test_latent_sampler,
        sos_deformation_sampler,
        sos_train_disentanglement_sampler,
        sos_validation_disentanglement_sampler,
        sos_test_disentanglement_sampler,
        sos_grid_sampler,
        sos_interpolation_sampler,
    ),
)
SOS_BASELINE_EVALUATION = replace(
    VAE_BASELINE_EVALUATION,
    feeds=(sos_test_feed,),
    log_title="sos_baseline",
)
SOS_BASELINE_TRIAL = Trial(
    training=SOS_BASELINE,
    evaluation=SOS_BASELINE_EVALUATION,
)
sos_oho_inner = sgd(
    trained=(VAE_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.1)),
    weight_decay=("wd", Constant(0.000001)),
    momentum=("mom", Constant(0.0)),
    optstate="opt",
)
sos_oho_train_step = (
    vae_training.reparam(
        gradient_clip(
            names=VAE_WEIGHTS,
            kind=HardClip(1.0),
            memory="clip",
        )
    )
    >> seed()
).learn(sos_oho_inner)
sos_oho_tracked = sos_oho_train_step.gradient(
    finite_difference(
        rule=changed(
            rule=rtrl(
                targets=VAE_META_TARGETS,
                states=sos_oho_inner.state,
                influence="influence_of_hyperparameters",
            ),
            changes=(
                Damped(mu=1e-4),
                Mixed(beta=0.1),
            ),
        ),
        epsilon=1e-3,
        step=Relative(),
    )
).rename(
    prefixed(
        names=VAE_OWN | {"clip"},
        prefix="train_",
    )
)
sos_meta = projected(
    opt=gradient_logged(
        opt=adam(
            trained=(VAE_META_TARGETS, Fresh()),
            learning_rate=("meta_lr", Constant(0.0001)),
            weight_decay=("meta_wd", Constant(0.0)),
            momentum=("meta_mom", Constant(0.99)),
            b2=0.999,
            eps=1e-8,
            eps_root=0.0,
            optstate="meta_opt",
        ),
        logs=(("hypergradient", Values()),),
    ),
    names=VAE_META_TARGETS,
    low=0.0,
    high=math.inf,
)
oho_sos = (
    vae_oho_tested
    >> drop()
    >> observed(
        names=VAE_META_TARGETS,
        logs=(("hyperparameter", Values()),),
    )
    >> sos_oho_tracked
    >> influence_observed(
        influence="influence_of_hyperparameters",
        targets=VAE_META_TARGETS,
        logs=(("influence_norm", L2()),),
    )
    >> vae_oho_held_out
    >> seed()
).learn(sos_meta)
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
MEMSCAN_WEIGHTS = frozenset({"lstm", "V", "c"})
MEMSCAN_MAPPED = frozenset({"x", "tgt", "h", "cell", "M"})
MEMSCAN_CARRIED = frozenset({"h", "cell", "M"})
MEMSCAN_OWN = MEMSCAN_MAPPED | {"loss", "resets", "clip"}

memscan_lstm = lstm(
    n_in=MEMSCAN_PIXELS + MEMSCAN_CELL,
    n=MEMSCAN_CELL,
    use_bias=True,
    weights="lstm",
    time_constant=("alpha", Constant(1.0)),
    hidden=("h", Zeros(), Stored()),
    memory=("cell", Zeros(), Stored()),
)
memscan_memory = memory_scan(
    inner=memscan_lstm,
    inputs=source(name="x", shape=(1, 28, 28)) >> reshape((MEMSCAN_PIXELS,)),
    slots=MEMSCAN_SLOTS,
    cell_shape=(MEMSCAN_CELL,),
    memory=("M", Zeros(), Stored()),
)
memscan_readout = linear(
    n_in=MEMSCAN_CELL,
    n=MEMSCAN_CLASSES,
    weights=("V", LecunNormal()),
) >> bias(
    shape=(MEMSCAN_CLASSES,),
    offset=("c", Zeros()),
)
memscan_example = paired(
    main=memscan_memory >> memscan_readout,
    other=source(name="tgt", shape=()),
) >> cross_entropy_with_integer_labels(
    mask_value=LABEL_MASK,
    reduction=PerExample(),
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
memscan_learner = adam(
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.00001)),
    momentum=("mom", Constant(0.9)),
    b2=0.999,
    eps=1e-8,
    eps_root=0.0,
    optstate="opt",
)
memscan_train_step = (
    (
        memscan_training.reparam(
            gradient_clip(
                names=MEMSCAN_WEIGHTS,
                kind=HardClip(1.0),
                memory="clip",
            )
        )
        >> seed()
    )
    .learn(memscan_learner)
    .reset(
        to_reset=MEMSCAN_CARRIED,
        prng="resets",
        when=Always(),
    )
    .rename(
        prefixed(
            names=MEMSCAN_OWN,
            prefix="train_",
        )
    )
)
memscan_held_out = held_out_pass(
    body=memscan_validation,
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    to_reset=MEMSCAN_CARRIED,
    prng="resets",
    own=MEMSCAN_OWN,
    prefix="val_",
)
memscan_tested = held_out_pass(
    body=memscan_test,
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    to_reset=MEMSCAN_CARRIED,
    prng="resets",
    own=MEMSCAN_OWN,
    prefix="test_",
)
memscan_evaluated = pooled_pass(
    body=memscan_example.batch(
        to_map=MEMSCAN_MAPPED,
        size=MEMSCAN_TEST_BATCH,
    ),
    batches=MEMSCAN_TEST_BATCHES,
    reduce=masked_mean(),
    trained=(MEMSCAN_WEIGHTS, Fresh()),
    to_reset=MEMSCAN_CARRIED,
    prng="resets",
    own=MEMSCAN_OWN,
    prefix="test_",
)
memscan_tiny = memscan_tested >> drop() >> memscan_train_step >> memscan_held_out >> drop()
memscan_train_data = Mnist(
    train=True,
    pixels=Normalize(mean=MNIST_MEAN, std=MNIST_STD),
    cut=Whole(),
    spurious_pixel=False,
)
memscan_train_feed, memscan_validation_feed, memscan_test_feed = train_validation_test(
    train_and_validation=Examples(dataset=memscan_train_data, names=("x", "tgt")),
    test=Examples(dataset=replace(memscan_train_data, train=False), names=("x", "tgt")),
    sizes=(50_000, 10_000),
    test_size=MEMSCAN_TEST_POOL,
    seed=1,
    padding={"x": UNLABELED_MASK, "tgt": LABEL_MASK},
)
MEMSCAN_TINY = Experiment(
    program=memscan_tiny,
    feeds=(memscan_train_feed, memscan_validation_feed, memscan_test_feed),
    root=DATA_ROOT,
    steps_per_call=500,
    calls=15,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    must_stay_finite=frozenset({"train_loss"}),
    checkpoint_every=0,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="no_oho",
    logs=(Hdf5Log(directory=LOG_ROOT),),
    samplers=(),
)
MEMSCAN_TINY_EVALUATION = replace(
    MEMSCAN_TINY,
    program=memscan_evaluated,
    feeds=(memscan_test_feed,),
    steps_per_call=1,
    calls=1,
    must_stay_finite=frozenset({"test_loss"}),
    checkpoint_every=0,
    samplers=(),
)
MEMSCAN_TINY_TRIAL = Trial(
    training=MEMSCAN_TINY,
    evaluation=MEMSCAN_TINY_EVALUATION,
)

DELAY_ADD_FIRST = 15
DELAY_ADD_SECOND = 17
DELAY_ADD_HIDDEN = 32
DELAY_ADD_WINDOW = 16
DELAY_ADD_STREAM_STEPS = 100_000
DELAY_ADD_TEST_STREAM_STEPS = 5_000
DELAY_ADD_SEQUENCE_STEPS = 100
DELAY_ADD_SEQUENCES = 1_000
DELAY_ADD_TEST_SEQUENCES = 100
DELAY_ADD_BATCH = 10
DELAY_ADD_WEIGHTS = frozenset({"W", "U", "b", "V", "c"})
DELAY_ADD_RECURRENT = frozenset({"W", "U", "b"})
DELAY_ADD_CARRIED = frozenset({"h", "influence"})
DELAY_ADD_ONLINE_OWN = DELAY_ADD_CARRIED | {"x", "y", "loss"}
DELAY_ADD_SEQUENCE_OWN = DELAY_ADD_ONLINE_OWN | {"starts", "resets"}
DELAY_ADD_TEST_OWN = frozenset({"x", "y", "h", "loss", "resets"})
DELAY_ADD_PADDING = {"x": 0.0, "y": LABEL_MASK, "starts": 0.0}

delay_add_cell = rnn(
    n_in=2,
    n=DELAY_ADD_HIDDEN,
    act=Tanh(),
    w_rec="W",
    w_in="U",
    offset="b",
    normalization=("ln", NoNorm()),
    time_constant=("alpha", Constant(1.0)),
    hidden=("h", Zeros(), Stored()),
)
delay_add_tracked = delay_add_cell.gradient(
    rtrl(
        targets=DELAY_ADD_RECURRENT,
        states=frozenset({"h"}),
        influence="influence",
    )
)
delay_add_readout = linear(
    n_in=DELAY_ADD_HIDDEN,
    n=2,
    weights=("V", LecunNormal()),
) >> bias(
    shape=(2,),
    offset=("c", Zeros()),
)


def delay_add_step(recurrent: Term[jax.Array, jax.Array]) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    return paired(
        main=source(name="x", shape=(2,)) >> recurrent >> delay_add_readout,
        other=source(name="y", shape=(2,)),
    ) >> cross_entropy(
        mask_value=LABEL_MASK,
        reduction=PerExample(),
    )


delay_add_learner = adam(
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    learning_rate=("lr", Constant(0.001)),
    weight_decay=("wd", Constant(0.0)),
    momentum=("mom", Constant(0.9)),
    b2=0.999,
    eps=1e-8,
    eps_root=0.0,
    optstate="opt",
)
delay_add_online = (
    (
        delay_add_step(delay_add_tracked).scan(
            to_scan=frozenset({"x", "y"}),
            length=DELAY_ADD_WINDOW,
        )
        >> log_labeled_mean("loss")
        >> masked_mean()
        >> seed()
    )
    .learn(delay_add_learner)
    .rename(
        prefixed(
            names=DELAY_ADD_ONLINE_OWN,
            prefix="train_",
        )
    )
)
delay_add_sequences = (
    (
        delay_add_step(
            delay_add_tracked.reset(
                to_reset=DELAY_ADD_CARRIED,
                prng="resets",
                when=Flagged(name="starts"),
            )
        )
        .scan(
            to_scan=frozenset({"x", "y", "starts"}),
            length=DELAY_ADD_WINDOW,
        )
        .batch(
            to_map=DELAY_ADD_CARRIED | {"x", "y", "starts"},
            size=DELAY_ADD_BATCH,
        )
        >> log_labeled_mean("loss")
        >> masked_mean()
        >> seed()
    )
    .learn(delay_add_learner)
    .rename(
        prefixed(
            names=DELAY_ADD_SEQUENCE_OWN,
            prefix="train_",
        )
    )
)
delay_add_online_tested = held_out_pass(
    body=(
        delay_add_step(delay_add_cell).scan(
            to_scan=frozenset({"x", "y"}),
            length=DELAY_ADD_TEST_STREAM_STEPS,
        )
        >> masked_mean()
        >> log("loss")
    ),
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    to_reset=frozenset({"h"}),
    prng="resets",
    own=DELAY_ADD_TEST_OWN,
    prefix="test_",
)
delay_add_sequences_tested = held_out_pass(
    body=(
        delay_add_step(delay_add_cell)
        .scan(
            to_scan=frozenset({"x", "y"}),
            length=DELAY_ADD_SEQUENCE_STEPS,
        )
        .batch(
            to_map=frozenset({"x", "y", "h"}),
            size=DELAY_ADD_TEST_SEQUENCES,
        )
        >> masked_mean()
        >> log("loss")
    ),
    trained=(DELAY_ADD_WEIGHTS, Fresh()),
    to_reset=frozenset({"h"}),
    prng="resets",
    own=DELAY_ADD_TEST_OWN,
    prefix="test_",
)
delay_add_online_data = DelayAdd(
    first_delay=DELAY_ADD_FIRST,
    second_delay=DELAY_ADD_SECOND,
    stretch=1,
    bits=DELAY_ADD_STREAM_STEPS,
    count=1,
    mask_value=LABEL_MASK,
    seed=0,
)
delay_add_sequence_data = replace(
    delay_add_online_data,
    bits=DELAY_ADD_SEQUENCE_STEPS,
    count=DELAY_ADD_SEQUENCES,
)
DELAY_ADD_ONLINE = Experiment(
    program=delay_add_online,
    feeds=(
        Feed(
            pool=Examples(dataset=delay_add_online_data, names=("x", "y")),
            prefix="train_",
            shuffle=False,
            padding=DELAY_ADD_PADDING,
        ),
    ),
    root=DATA_ROOT,
    steps_per_call=250,
    calls=25,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    must_stay_finite=frozenset({"train_loss"}),
    checkpoint_every=5,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(),
)
DELAY_ADD_ONLINE_EVALUATION = replace(
    DELAY_ADD_ONLINE,
    program=delay_add_online_tested,
    feeds=(
        Feed(
            pool=Examples(
                dataset=replace(
                    delay_add_online_data,
                    bits=DELAY_ADD_TEST_STREAM_STEPS,
                    seed=1,
                ),
                names=("x", "y"),
            ),
            prefix="test_",
            shuffle=False,
            padding=DELAY_ADD_PADDING,
        ),
    ),
    steps_per_call=1,
    calls=1,
    must_stay_finite=frozenset({"test_loss"}),
    checkpoint_every=0,
    samplers=(),
)
DELAY_ADD_ONLINE_TRIAL = Trial(
    training=DELAY_ADD_ONLINE,
    evaluation=DELAY_ADD_ONLINE_EVALUATION,
)
DELAY_ADD_SEQUENCES = Experiment(
    program=delay_add_sequences,
    feeds=(
        Feed(
            pool=WithStarts(
                of=Examples(dataset=delay_add_sequence_data, names=("x", "y")),
                along="x",
                name="starts",
            ),
            prefix="train_",
            shuffle=True,
            padding=DELAY_ADD_PADDING,
        ),
    ),
    root=DATA_ROOT,
    steps_per_call=70,
    calls=100,
    global_seed=14,
    parameter_seed=1,
    loader_seed=1,
    prefetch_buffer_size=2,
    must_stay_finite=frozenset({"train_loss"}),
    checkpoint_every=25,
    checkpoint_root=CHECKPOINT_ROOT,
    log_every=1,
    log_title="train",
    logs=(
        Hdf5Log(directory=LOG_ROOT),
        MatplotlibLog(directory=LOG_ROOT),
    ),
    samplers=(),
)
DELAY_ADD_SEQUENCES_EVALUATION = replace(
    DELAY_ADD_SEQUENCES,
    program=delay_add_sequences_tested,
    feeds=(
        Feed(
            pool=Examples(
                dataset=replace(
                    delay_add_sequence_data,
                    count=DELAY_ADD_TEST_SEQUENCES,
                    seed=1,
                ),
                names=("x", "y"),
            ),
            prefix="test_",
            shuffle=False,
            padding=DELAY_ADD_PADDING,
        ),
    ),
    steps_per_call=1,
    calls=1,
    must_stay_finite=frozenset({"test_loss"}),
    checkpoint_every=0,
    samplers=(),
)
DELAY_ADD_SEQUENCES_TRIAL = Trial(
    training=DELAY_ADD_SEQUENCES,
    evaluation=DELAY_ADD_SEQUENCES_EVALUATION,
)
