import jax
import jax.numpy as jnp

from meta_learn_lib.choices.priors import GaussianPrior
from meta_learn_lib.choices.reductions import PerExample
from meta_learn_lib.environment.shared_gradient import SummedInside
from meta_learn_lib.language.build import build
from meta_learn_lib.language.term import Term
from meta_learn_lib.library.layers import gaussian_sample
from meta_learn_lib.library.losses import kl_gaussian, masked_mean, squared_error

from .small_programs import started

MASK = -100.0
STANDARD_NORMAL = GaussianPrior(mu=0.0, log_var=0.0)
MU = jnp.array([[0.5, -0.3], [0.0, 1.2], [-1.0, 0.7]])
LOG_VAR = jnp.array([[-0.2, 0.1], [0.0, -0.5], [0.3, -0.3]])
IMAGES = jnp.arange(12.0).reshape(3, 1, 2, 2) / 10
LAST_IS_BLANK = IMAGES.at[2].set(MASK)


def mean_over_examples[X](loss: Term[X, tuple[jax.Array, jax.Array]], examples: X) -> jax.Array:
    def one(example: X) -> tuple[jax.Array, jax.Array]:
        parameters, state = started(loss)
        (_, sum_and_count), _ = build(loss).step.arrow.run((parameters, (state, example))).value
        return sum_and_count

    parameters, state = started(masked_mean())
    (_, mean), _ = build(masked_mean()).step.arrow.run((parameters, (state, jax.vmap(one)(examples)))).value
    return mean


def kl(mu: jax.Array, log_var: jax.Array, images: jax.Array, prior: GaussianPrior) -> jax.Array:
    loss = kl_gaussian(prior=prior, mask_value=MASK, reduction=PerExample())
    return mean_over_examples(loss, ((mu, log_var), images))


def kl_by_hand(mu: jax.Array, log_var: jax.Array) -> jax.Array:
    return 0.5 * jnp.sum(jnp.exp(log_var) + mu**2 - 1.0 - log_var, axis=1)


def test_kl_equals_the_closed_form():
    assert jnp.allclose(kl(MU, LOG_VAR, IMAGES, STANDARD_NORMAL), jnp.mean(kl_by_hand(MU, LOG_VAR)), rtol=1e-12)


def test_kl_to_another_prior_equals_its_integral():
    prior = GaussianPrior(mu=0.4, log_var=0.6)
    z = jnp.linspace(-20.0, 20.0, 400_001)
    log_q = jax.scipy.stats.norm.logpdf(z, 0.5, jnp.exp(-0.1))
    log_p = jax.scipy.stats.norm.logpdf(z, 0.4, jnp.exp(0.3))
    integral = jnp.trapezoid(jnp.exp(log_q) * (log_q - log_p), z)
    found = kl(jnp.array([[0.5]]), jnp.array([[-0.2]]), IMAGES[:1], prior)
    assert jnp.allclose(found, integral, rtol=1e-8)


def test_a_blank_example_counts_neither_in_the_kl_nor_in_its_mean():
    assert jnp.allclose(kl(MU, LOG_VAR, LAST_IS_BLANK, STANDARD_NORMAL), jnp.mean(kl_by_hand(MU, LOG_VAR)[:2]))


def test_a_blank_example_that_overflows_gives_no_nan_and_no_gradient():
    huge = LOG_VAR.at[2].set(5e9)
    loss, gradient = jax.value_and_grad(kl, argnums=1)(MU, huge, LAST_IS_BLANK, STANDARD_NORMAL)
    assert jnp.isfinite(loss)
    assert jnp.all(jnp.isfinite(gradient))
    assert jnp.all(gradient[2] == 0.0)
    assert jnp.allclose(gradient[:2], 0.5 * (jnp.exp(LOG_VAR[:2]) - 1.0) / 2)


def test_reconstruction_sums_over_pixels_and_averages_over_the_examples_that_count():
    predicted = IMAGES + 0.5
    loss = squared_error(mask_value=MASK, reduction=PerExample())
    assert jnp.allclose(mean_over_examples(loss, (predicted, IMAGES)), 4 * 0.5**2)
    assert jnp.allclose(mean_over_examples(loss, (predicted.at[2].set(999.0), LAST_IS_BLANK)), 4 * 0.5**2)


def test_every_example_of_a_batch_gets_its_own_noise_and_every_step_new_noise():
    moments = (jnp.zeros((1000, 2)), jnp.full((1000, 2), jnp.log(4.0)))
    sampler = gaussian_sample("noise").batch(
        to_map=frozenset({"noise"}),
        size=1000,
        shared_gradient=SummedInside(),
    )
    parameters, state = started(sampler)
    machine = build(sampler)
    (next_state, first), _ = machine.step.arrow.run((parameters, (state, moments))).value
    (_, second), _ = machine.step.arrow.run((parameters, (next_state, moments))).value
    assert jnp.unique(first).size == 2000
    assert not jnp.any(first == second)
    assert jnp.abs(jnp.std(first) - 2.0) < 0.15
