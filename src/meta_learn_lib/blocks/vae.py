from collections.abc import Mapping
import jax

from ..choices.activations import Relu, activation
from ..choices.initializers import Constant, LecunNormal, Zeros
from ..choices.norms import GroupNorm
from ..choices.priors import GaussianPrior
from ..choices.reductions import PerExample
from ..choices.starters import Fresh
from ..data.datasets import Grid, Pixels, PriorDraws, Quantile
from ..data.streams import DataStream, FromRun
from ..data.pools import AnyRows, Examples, Part, Pool, Split
from ..language.term import Term
from ..library.layers import bias, conv2d, conv_transpose2d, gaussian_sample, linear, norm, source, weighted
from ..library.losses import kl_gaussian, masked_mean, squared_error
from ..library.wiring import add, copy, drop, fst, halves, identity, interpolate, log, paired, reshape
from ..reports.disentanglement import Metric
from ..reports.reports import (
    DisentanglementReporter,
    GridDeformationReporter,
    GridReporter,
    ImageReporter,
    LabelledGridReporter,
    UmapReporter,
)
from ..runner.run import Sampler
from ..utility.util import prefixed
from .names import LOSS, RESETS
from .setups import held_out_pass

VAE_MAPPED = frozenset({"image", "noise"})
VAE_CARRIED = frozenset[str]()
VAE_OWN = VAE_MAPPED | {LOSS, "reconstruction", "kl", RESETS}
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

vae_image = source(name="image", shape=(1, 28, 28))


def vae_encoder(latent: int) -> Term[jax.Array, jax.Array]:
    return (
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
        >> linear(n_in=128 * 4 * 4, n=2 * latent, weights=("encoder_out", LecunNormal()))
        >> bias(shape=(2 * latent,), offset=("encoder_out_bias", Zeros()))
    )


def vae_decoder(latent: int) -> Term[jax.Array, jax.Array]:
    return (
        linear(n_in=latent, n=128 * 4 * 4, weights=("decoder_proj", LecunNormal()))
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


def vae_reconstruction_and_kl(
    latent: int,
    prior: GaussianPrior,
    unlabeled_mask: float,
) -> Term[tuple[()], tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]]:
    reconstruction = paired(
        main=gaussian_sample("noise") >> vae_decoder(latent=latent),
        other=vae_image,
    ) >> squared_error(
        mask_value=unlabeled_mask,
        reduction=PerExample(),
    )
    divergence = paired(
        main=identity(),
        other=vae_image,
    ) >> kl_gaussian(
        prior=prior,
        mask_value=unlabeled_mask,
        reduction=PerExample(),
    )
    return vae_image >> vae_encoder(latent=latent) >> halves() >> copy() >> (reconstruction @ divergence)


def weighted_elbo(
    beta: float,
) -> Term[tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]], jax.Array]:
    return (
        (masked_mean() >> log("reconstruction")) @ (masked_mean() >> log("kl") >> weighted(("beta", Constant(beta))))
    ) >> add()


def vae_latent_mean(latent: int) -> Term[jax.Array, jax.Array]:
    return vae_encoder(latent=latent) >> halves() >> fst()


def vae_labelled_code(latent: int, label_shape: tuple[int, ...]) -> Term[tuple[()], tuple[jax.Array, jax.Array]]:
    return paired(
        main=vae_image >> vae_latent_mean(latent=latent),
        other=source(name="label", shape=label_shape),
    )


def vae_prior_sampler(
    latent: int,
    prior: GaussianPrior,
    samples: int,
    pixels: Pixels,
    unlabeled_mask: float,
    every: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                (
                    source(
                        name="z",
                        shape=(latent,),
                    )
                    >> vae_decoder(latent=latent)
                ).batch(
                    to_map=frozenset({"z"}),
                    size=samples,
                )
                >> log("prediction")
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"z", "prediction", RESETS}),
            prefix="prior_",
        ),
        streams=(
            DataStream(
                pool=Examples(
                    dataset=PriorDraws(
                        prior=prior,
                        shape=(latent,),
                        count=samples,
                        seed=0,
                    ),
                    names=("z",),
                ),
                prefix="prior_",
                shuffle=False,
                padding={"z": unlabeled_mask},
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=True,
        reporter=ImageReporter(
            title="vae_samples",
            log="prior_prediction",
            pixels=pixels,
        ),
    )


def vae_latent_sampler(
    latent: int,
    label_shape: tuple[int, ...],
    samples: int,
    pool: Pool,
    title: str,
    padding: Mapping[str, float],
    every: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(latent=latent, label_shape=label_shape).batch(
                    to_map=frozenset({"image", "label"}),
                    size=samples,
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="latent_",
        ),
        streams=(
            DataStream(
                pool=Part(
                    split=Split(
                        of=pool,
                        parts={"latent_": samples},
                        cut=AnyRows(),
                        seed=42,
                    ),
                    name="latent_",
                ),
                prefix="latent_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=False,
        reporter=UmapReporter(
            title=title,
            points="latent_prediction",
            labels="latent_label",
        ),
    )


def vae_grid_sampler(
    latent: int,
    prior: GaussianPrior,
    per_axis: int,
    pixels: Pixels,
    unlabeled_mask: float,
    every: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                paired(
                    main=source(name="z", shape=(latent,)) >> vae_decoder(latent=latent),
                    other=source(name="z", shape=(latent,)),
                ).batch(
                    to_map=frozenset({"z"}),
                    size=per_axis**latent,
                )
                >> (log("prediction") @ log("point"))
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"z", "prediction", "point", RESETS}),
            prefix="grid_",
        ),
        streams=(
            DataStream(
                pool=Examples(
                    dataset=Grid(
                        dimensions=latent,
                        low=0.05,
                        high=0.95,
                        per_axis=per_axis,
                        spacing=Quantile(prior=prior),
                    ),
                    names=("z",),
                ),
                prefix="grid_",
                shuffle=False,
                padding={"z": unlabeled_mask},
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=False,
        reporter=LabelledGridReporter(
            title="vae_grid",
            images="grid_prediction",
            points="grid_point",
            rows=per_axis,
            columns=per_axis,
            row_label="z0",
            column_label="z1",
            pixels=pixels,
        ),
    )


def vae_interpolation_sampler(
    latent: int,
    pairs: int,
    steps: int,
    pool: Pool,
    pixels: Pixels,
    padding: Mapping[str, float],
    every: int,
) -> Sampler:
    ends = Split(
        of=pool,
        parts={"from_": pairs, "to_": pairs},
        cut=AnyRows(),
        seed=42,
    )
    return Sampler(
        program=held_out_pass(
            body=(
                (
                    paired(
                        main=(vae_image >> vae_latent_mean(latent=latent)).rename(
                            prefixed(
                                names=frozenset({"image"}),
                                prefix="from_",
                            )
                        ),
                        other=(vae_image >> vae_latent_mean(latent=latent)).rename(
                            prefixed(
                                names=frozenset({"image"}),
                                prefix="to_",
                            )
                        ),
                    )
                    >> interpolate(steps=steps)
                    >> vae_decoder(latent=latent).batch(
                        to_map=frozenset(),
                        size=steps,
                    )
                ).batch(
                    to_map=frozenset({"from_image", "to_image"}),
                    size=pairs,
                )
                >> log("prediction")
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"from_image", "to_image", "prediction", RESETS}),
            prefix="interp_",
        ),
        streams=(
            DataStream(
                pool=Part(split=ends, name="from_"),
                prefix="interp_from_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
            DataStream(
                pool=Part(split=ends, name="to_"),
                prefix="interp_to_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=False,
        reporter=GridReporter(
            title="vae_interp",
            images="interp_prediction",
            rows=1,
            columns=steps,
            pixels=pixels,
        ),
    )


def vae_disentanglement_sampler(
    latent: int,
    label_shape: tuple[int, ...],
    samples: int,
    pool: Pool,
    title: str,
    metrics: Mapping[str, Metric],
    padding: Mapping[str, float],
    every: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(latent=latent, label_shape=label_shape).batch(
                    to_map=frozenset({"image", "label"}),
                    size=samples,
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="codes_",
        ),
        streams=(
            DataStream(
                pool=Part(
                    split=Split(
                        of=pool,
                        parts={"codes_": samples},
                        cut=AnyRows(),
                        seed=42,
                    ),
                    name="codes_",
                ),
                prefix="codes_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=False,
        reporter=DisentanglementReporter(
            title=title,
            points="codes_prediction",
            factors="codes_label",
            metrics=metrics,
        ),
    )


def vae_deformation_sampler(
    latent: int,
    per_axis: int,
    pool: Pool,
    label_names: tuple[str, str],
    padding: Mapping[str, float],
    every: int,
) -> Sampler:
    return Sampler(
        program=held_out_pass(
            body=(
                vae_labelled_code(latent=latent, label_shape=(2,)).batch(
                    to_map=frozenset({"image", "label"}),
                    size=per_axis**2,
                )
                >> (log("prediction") @ log("label"))
                >> drop()
            ),
            trained=(VAE_WEIGHTS, Fresh()),
            to_reset=VAE_CARRIED,
            prng=RESETS,
            own=frozenset({"image", "label", "prediction", RESETS}),
            prefix="deform_",
        ),
        streams=(
            DataStream(
                pool=pool,
                prefix="deform_",
                shuffle=False,
                padding=padding,
                picking=(),
                seed=FromRun(),
            ),
        ),
        every=every,
        new_draws_each_time=False,
        reporter=GridDeformationReporter(
            title="vae_latent_grid",
            points="deform_prediction",
            labels="deform_label",
            per_axis=per_axis,
            x_label="z0",
            y_label="z1",
            label_names=label_names,
        ),
    )
