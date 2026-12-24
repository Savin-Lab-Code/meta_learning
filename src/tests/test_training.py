import doctest
from dataclasses import replace
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import PyTree

from meta_learn_lib.choices.products import Relative
from meta_learn_lib.choices.step_changes import Damped
from meta_learn_lib.training.learners import Adam, Sgd
from meta_learn_lib.training import models, trainers
from meta_learn_lib.training.models import EachAlone, GoesOn, Recurrent, StartsOver, Steps, from_loss
from meta_learn_lib.training.rules import Backprop, Changed, GradientRule, Measured, Rtrl, Uoro
from meta_learn_lib.training.trainers import FirstOrder, Range, SecondOrder, learn_the_start, train, tune_while_training
from meta_learn_lib.utility.distributions import rademacher

INPUTS, HIDDEN, OUTPUTS, EXAMPLES = 3, 5, 2, 4
WINDOWS, WINDOW = 3, 4
POSITIVE = Range(low=0.0, high=jnp.inf)
KEY = jax.random.key(0)


def normal(number: int, shape: tuple[int, ...]) -> jax.Array:
    return jax.random.normal(jax.random.key(number), shape)


def biggest_gap(found: PyTree, true: PyTree) -> float:
    found_arrays, true_arrays = eqx.filter(found, eqx.is_array), eqx.filter(true, eqx.is_array)
    gaps = jax.tree.map(lambda a, b: jnp.max(jnp.abs(a - b)), found_arrays, true_arrays)
    return max(jax.tree.leaves(gaps))


def network(params: PyTree, x: jax.Array) -> jax.Array:
    hidden = jnp.tanh(x @ params["first"]["w"] + params["first"]["b"])
    return hidden @ params["second"]


def squared_loss(params: PyTree, batch: PyTree) -> jax.Array:
    x, y = batch
    return jnp.mean((network(params, x) - y) ** 2)


def loss_with_l2(params: PyTree, hyperparameters, batch: PyTree, key: jax.Array) -> jax.Array:
    size = sum(jnp.sum(w**2) for w in jax.tree.leaves(params))
    return squared_loss(params, batch) + hyperparameters["l2"] * size


PARAMS = {
    "first": {"w": normal(1, (INPUTS, HIDDEN)), "b": jnp.zeros(HIDDEN)},
    "second": normal(2, (HIDDEN, OUTPUTS)),
}


def batch_number(number: int, leading: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    return normal(100 + number, (*leading, EXAMPLES, INPUTS)), normal(200 + number, (*leading, EXAMPLES, OUTPUTS))


def descended(params: PyTree, gradient: PyTree, rate: jax.Array) -> PyTree:
    return jax.tree.map(lambda w, g: w - rate * g, params, gradient)


def test_a_plain_loss_learns_its_learning_rate_and_a_number_inside_it_as_plain_jax_does():
    steps, outer_rate = 4, 0.01
    training = [batch_number(number, ()) for number in range(steps)]
    validation = [batch_number(10 + number, ()) for number in range(steps)]
    tuner = tune_while_training(
        training=from_loss(loss_with_l2),
        validation_loss=squared_loss,
        hyperparameters={"l2": 0.02},
        learned={"learning_rate": POSITIVE, "l2": POSITIVE},
        inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.9),
        through_training=Rtrl(),
        tracked={"params", "optimizer"},
        outer=Sgd(learning_rate=outer_rate, weight_decay=0.0, momentum=0.0),
    )
    state = tuner.init(PARAMS, KEY)

    def trained(changes: tuple[jax.Array, jax.Array], used: list[tuple[jax.Array, jax.Array]]) -> PyTree:
        rate_change, l2_change = changes
        params, speed = PARAMS, jax.tree.map(jnp.zeros_like, PARAMS)
        for (rate, l2), batch in zip(used, training):
            gradient = jax.grad(loss_with_l2)(params, {"l2": l2 + l2_change}, batch, KEY)
            speed = jax.tree.map(lambda v, g: 0.9 * v + g, speed, gradient)
            params = descended(params, speed, rate + rate_change)
        return params

    used: list[tuple[jax.Array, jax.Array]] = []
    rate, l2 = jnp.asarray(0.1), jnp.asarray(0.02)
    nothing = (jnp.asarray(0.0), jnp.asarray(0.0))
    for training_batch, validation_batch in zip(training, validation):
        state, logs = tuner.step(state, training_batch, validation_batch)
        used.append((rate, l2))

        def loss_after(changes: tuple[jax.Array, jax.Array]) -> jax.Array:
            return squared_loss(trained(changes, used), validation_batch)

        value, (rate_gradient, l2_gradient) = jax.value_and_grad(loss_after)(nothing)
        rate = jnp.maximum(rate - outer_rate * rate_gradient, 0.0)
        l2 = jnp.maximum(l2 - outer_rate * l2_gradient, 0.0)
        assert jnp.allclose(logs["validation_loss"], value, rtol=1e-12)
        assert biggest_gap(state.params, trained(nothing, used)) < 1e-12
        assert jnp.allclose(state.hyperparameters["learning_rate"], rate, rtol=0, atol=1e-12)
        assert jnp.allclose(state.hyperparameters["l2"], l2, rtol=0, atol=1e-12)
    assert abs(rate - 0.1) > 1e-3
    assert abs(l2 - 0.02) > 1e-3


def test_params_may_be_an_equinox_module():
    module = eqx.nn.MLP(INPUTS, OUTPUTS, HIDDEN, 1, key=KEY)

    def module_loss(params: PyTree, batch: PyTree) -> jax.Array:
        x, y = batch
        return jnp.mean((jax.vmap(params)(x) - y) ** 2)

    trainer = train(
        training=from_loss(lambda params, hyperparameters, batch, key: module_loss(params, batch)),
        inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
    )
    state, _ = trainer.step(trainer.init(module, KEY), batch_number(0, ()))
    gradient = eqx.filter_grad(module_loss)(module, batch_number(0, ()))
    true = eqx.apply_updates(module, jax.tree.map(lambda g: -0.1 * g, gradient))
    assert biggest_gap(state.params, true) < 1e-12
    assert jax.vmap(state.params)(normal(3, (EXAMPLES, INPUTS))).shape == (EXAMPLES, OUTPUTS)


def test_the_loss_gets_a_new_key_at_every_step():
    def noisy_loss(params: PyTree, hyperparameters, batch: PyTree, key: jax.Array) -> jax.Array:
        return params["w"] * 0.0 + jax.random.uniform(key)

    trainer = train(
        training=from_loss(noisy_loss),
        inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
    )
    state = trainer.init({"w": jnp.asarray(1.0)}, KEY)
    losses = []
    for _ in range(3):
        state, logs = trainer.step(state, ())
        losses.append(float(logs["training_loss"]))
    assert len(set(losses)) == 3


@pytest.mark.parametrize(
    ("hyperparameters", "learned", "said"),
    [
        ({"l2": 0.1}, {"l3": POSITIVE}, "l3"),
        ({"learning_rate": 0.1}, {"learning_rate": POSITIVE}, "learning_rate"),
    ],
    ids=["a name nobody has", "a name the optimizer has"],
)
def test_a_wrong_name_is_an_error_at_once(hyperparameters: dict[str, float], learned: dict[str, Range], said: str):
    learner = Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0)
    with pytest.raises(ValueError, match=said):
        tune_while_training(
            training=from_loss(loss_with_l2),
            validation_loss=squared_loss,
            hyperparameters=hyperparameters,
            learned=learned,
            inner=learner,
            through_training=Rtrl(),
            tracked={"params", "optimizer"},
            outer=learner,
        )


RNN_PARAMS = {
    "W": 0.8 * jnp.linalg.qr(normal(3, (HIDDEN, HIDDEN)))[0],
    "U": normal(4, (HIDDEN, INPUTS)),
    "V": normal(5, (OUTPUTS, HIDDEN)),
    "h0": 0.3 * jnp.ones(HIDDEN),
}


def rnn_step(params: PyTree, hyperparameters, memory: jax.Array, now: PyTree, key: jax.Array):
    x, y = now
    memory = jnp.tanh(params["W"] @ memory + params["U"] @ x)
    return memory, jnp.mean((params["V"] @ memory - y) ** 2)


def rnn(through_time: GradientRule, memory: StartsOver | GoesOn) -> Recurrent:
    return Recurrent(
        step=rnn_step,
        start=lambda params: params["h0"],
        time=Steps(count=WINDOW),
        examples=EachAlone(count=EXAMPLES),
        through_time=through_time,
        memory=memory,
    )


def windows() -> list[tuple[jax.Array, jax.Array]]:
    return [
        (normal(300 + number, (EXAMPLES, WINDOW, INPUTS)), normal(400 + number, (EXAMPLES, WINDOW, OUTPUTS)))
        for number in range(WINDOWS)
    ]


def rnn_loss(params: PyTree, stream: list[tuple[jax.Array, jax.Array]], at_first, at_edge) -> jax.Array:
    def one_example(xs: list[jax.Array], ys: list[jax.Array]) -> jax.Array:
        memory, losses = at_first(params["h0"]), []
        for number, (window_x, window_y) in enumerate(zip(xs, ys)):
            memory = memory if number == 0 else at_edge(memory, params["h0"])
            for x, y in zip(window_x, window_y):
                memory, loss = rnn_step(params, {}, memory, (x, y), KEY)
                losses.append(loss)
        return jnp.sum(jnp.stack(losses)) / WINDOW

    return jnp.mean(jax.vmap(one_example)([x for x, _ in stream], [y for _, y in stream]))


def same(memory: jax.Array) -> jax.Array:
    return memory


CASES = {
    "starts over, backprop": (Backprop(), StartsOver(), same, lambda memory, h0: h0),
    "starts over, rtrl": (Rtrl(), StartsOver(), same, lambda memory, h0: h0),
    "goes on, backprop cuts at the edges": (
        Backprop(),
        GoesOn(),
        jax.lax.stop_gradient,
        lambda memory, h0: jax.lax.stop_gradient(memory),
    ),
    "goes on, rtrl sees the whole stream": (Rtrl(), GoesOn(), same, lambda memory, h0: memory),
}


@pytest.mark.parametrize("case", CASES)
def test_a_model_with_memory_gets_the_gradient_its_rule_promises(case: str):
    through_time, memory, at_first, at_edge = CASES[case]
    tiny = 1e-7
    trainer = train(
        training=rnn(through_time, memory),
        inner=Sgd(learning_rate=tiny, weight_decay=0.0, momentum=0.0),
    )
    state = trainer.init(RNN_PARAMS, KEY)
    for window in windows():
        state, _ = trainer.step(state, window)
    found = jax.tree.map(lambda before, after: (before - after) / tiny, RNN_PARAMS, state.params)
    true = jax.grad(rnn_loss)(RNN_PARAMS, windows(), at_first, at_edge)
    assert biggest_gap(found, true) < 1e-5


def test_uoro_through_time_is_right_on_average():
    trainer = train(
        training=rnn(Uoro(distribution=rademacher), StartsOver()),
        inner=Sgd(learning_rate=1.0, weight_decay=0.0, momentum=0.0),
    )
    first, *_ = windows()

    def gradient_of_draw(key: jax.Array) -> PyTree:
        state, _ = trainer.step(trainer.init(RNN_PARAMS, key), first)
        return jax.tree.map(jnp.subtract, RNN_PARAMS, state.params)

    draws = jax.vmap(gradient_of_draw)(jax.random.split(KEY, 10_000))
    true = jax.grad(rnn_loss)(RNN_PARAMS, [first], same, lambda memory, h0: h0)
    for name, found in draws.items():
        error = jnp.std(found, axis=0) / jnp.sqrt(len(found))
        assert jnp.all(jnp.abs(jnp.mean(found, axis=0) - true[name]) < 5 * error + 1e-12)
    assert jnp.max(jnp.std(draws["W"], axis=0)) > 1e-3


@pytest.mark.parametrize(
    ("through_time", "memory"),
    [(Backprop(), StartsOver()), (Rtrl(), StartsOver()), (Backprop(), GoesOn())],
    ids=["starts over, backprop", "starts over, rtrl", "goes on, backprop"],
)
def test_a_model_with_memory_can_be_tuned_while_it_trains(through_time: GradientRule, memory: StartsOver | GoesOn):
    def rnn_step_with_scale(params: PyTree, hyperparameters, memory: jax.Array, now: PyTree, key: jax.Array):
        memory, loss = rnn_step(params, {}, memory, now, key)
        return memory, hyperparameters["scale"] * loss

    def window_loss(params: PyTree, memories: jax.Array, window: PyTree) -> tuple[jax.Array, jax.Array]:
        def one_example(example_memory: jax.Array, example: PyTree) -> tuple[jax.Array, jax.Array]:
            losses = []
            for now in zip(*example):
                example_memory, loss = rnn_step(params, {}, example_memory, now, KEY)
                losses.append(loss)
            return jnp.mean(jnp.stack(losses)), example_memory

        losses, memories = jax.vmap(one_example)(memories, window)
        return jnp.mean(losses), memories

    def at_start(params: PyTree) -> jax.Array:
        return jnp.tile(params["h0"], (EXAMPLES, 1))

    def fresh_loss(params: PyTree, window: PyTree) -> jax.Array:
        loss, _ = window_loss(params, at_start(params), window)
        return loss

    def trained_on_window(params: PyTree, memories: jax.Array, window: PyTree, rate: jax.Array):
        match memory:
            case StartsOver():
                return descended(params, jax.grad(fresh_loss)(params, window), rate), memories
            case GoesOn():
                gradient, next_memories = jax.grad(window_loss, has_aux=True)(params, memories, window)
                return descended(params, gradient, rate), next_memories

    match memory:
        case StartsOver():
            tracked = {"params"}
        case GoesOn():
            tracked = {"params", "memory"}
    tuner = tune_while_training(
        training=replace(rnn(through_time, memory), step=rnn_step_with_scale),
        validation_loss=fresh_loss,
        hyperparameters={"scale": 1.5},
        learned={"scale": Range(low=-jnp.inf, high=jnp.inf)},
        inner=Sgd(learning_rate=0.2, weight_decay=0.0, momentum=0.0),
        through_training=Rtrl(),
        tracked=tracked,
        outer=Sgd(learning_rate=1.0, weight_decay=0.0, momentum=0.0),
    )
    first, second, held_out = windows()
    state, _ = tuner.step(tuner.init(RNN_PARAMS, KEY), first, held_out)
    scale_after_one = state.hyperparameters["scale"]
    state, _ = tuner.step(state, second, held_out)

    def loss_after_two(change: jax.Array) -> jax.Array:
        params, memories = RNN_PARAMS, at_start(RNN_PARAMS)
        for scale, window in ((1.5, first), (scale_after_one, second)):
            params, memories = trained_on_window(params, memories, window, 0.2 * (scale + change))
        return fresh_loss(params, held_out)

    true = scale_after_one - jax.grad(loss_after_two)(jnp.asarray(0.0))
    assert abs(scale_after_one - 1.5) > 1e-4
    assert jnp.allclose(state.hyperparameters["scale"], true, rtol=1e-10)


@pytest.mark.parametrize("through_inner_steps", [Backprop(), Rtrl()], ids=["backprop", "rtrl"])
@pytest.mark.parametrize("order", [SecondOrder(), FirstOrder()], ids=["second order", "first order"])
def test_maml_from_a_plain_loss_equals_plain_jax(order: FirstOrder | SecondOrder, through_inner_steps: GradientRule):
    tasks, inner_steps, outer_rate = 3, 4, 0.05
    maml = learn_the_start(
        training=from_loss(loss_with_l2),
        validation_loss=squared_loss,
        hyperparameters={"l2": 0.02},
        learned={"learning_rate": POSITIVE},
        inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0),
        inner_steps=inner_steps,
        order=order,
        through_inner_steps=through_inner_steps,
        tasks=tasks,
        outer=Sgd(learning_rate=outer_rate, weight_decay=0.0, momentum=0.0),
    )
    support, query = batch_number(0, (tasks, inner_steps)), batch_number(1, (tasks,))
    state, logs = maml.step(maml.init(PARAMS, KEY), support, query)

    def loss_over_tasks(start: PyTree, rate: jax.Array) -> jax.Array:
        def one_task(task_support: PyTree, task_query: PyTree) -> jax.Array:
            params = start
            for batch in zip(*task_support):
                gradient = jax.grad(loss_with_l2)(params, {"l2": 0.02}, batch, KEY)
                match order:
                    case FirstOrder():
                        gradient = jax.lax.stop_gradient(gradient)
                params = descended(params, gradient, rate)
            return squared_loss(params, task_query)

        return jnp.mean(jax.vmap(one_task)(support, query))

    value, (start_gradient, rate_gradient) = jax.value_and_grad(loss_over_tasks, argnums=(0, 1))(
        PARAMS, jnp.asarray(0.1)
    )
    assert jnp.allclose(jnp.mean(logs["validation_loss"]), value, rtol=1e-12)
    assert biggest_gap(state.params, descended(PARAMS, start_gradient, jnp.asarray(outer_rate))) < 1e-12
    assert jnp.allclose(state.hyperparameters["learning_rate"], 0.1 - outer_rate * rate_gradient, rtol=1e-10)


def test_every_rule_and_learner_can_be_combined():
    adam = Adam(
        learning_rate=0.001,
        weight_decay=0.0,
        momentum=0.9,
        second_momentum=0.999,
        epsilon=1e-8,
        epsilon_root=1e-12,
    )
    for rule in (
        Uoro(distribution=rademacher),
        Measured(of=Rtrl(), epsilon=1e-3, step=Relative()),
        Measured(of=Changed(of=Rtrl(), changes=(Damped(mu=1e-4),)), epsilon=1e-3, step=Relative()),
    ):
        tuner = tune_while_training(
            training=from_loss(loss_with_l2),
            validation_loss=squared_loss,
            hyperparameters={"l2": 0.02},
            learned={"learning_rate": POSITIVE, "l2": POSITIVE},
            inner=adam,
            through_training=rule,
            tracked={"params", "optimizer"},
            outer=adam,
        )
        state = tuner.init(PARAMS, KEY)
        for number in range(2):
            state, logs = tuner.step(state, batch_number(number, ()), batch_number(10 + number, ()))
            assert jnp.isfinite(logs["validation_loss"])
        assert state.hyperparameters["learning_rate"] != 0.001


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_the_user_picks_if_the_memory_of_the_optimizer_is_tracked(momentum: float):
    def learned_rate(tracked: set[str]) -> tuple[jax.Array, int]:
        tuner = tune_while_training(
            training=from_loss(loss_with_l2),
            validation_loss=squared_loss,
            hyperparameters={"l2": 0.02},
            learned={"learning_rate": POSITIVE},
            inner=Sgd(learning_rate=0.1, weight_decay=0.0, momentum=momentum),
            through_training=Rtrl(),
            tracked=tracked,
            outer=Sgd(learning_rate=0.01, weight_decay=0.0, momentum=0.0),
        )
        state = tuner.init(PARAMS, KEY)
        rows, _ = state.state.influences["through_training"].shape
        for number in range(3):
            state, _ = tuner.step(state, batch_number(number, ()), batch_number(10 + number, ()))
        return state.hyperparameters["learning_rate"], rows

    everything, rows_of_everything = learned_rate({"params", "optimizer"})
    only_params, rows_of_params = learned_rate({"params"})
    assert rows_of_everything == 2 * rows_of_params
    assert jnp.allclose(only_params, everything, rtol=1e-12) == (momentum == 0.0)


@pytest.mark.parametrize(
    ("tracked", "said"),
    [({"params", "momentum"}, "momentum"), ({"optimizer"}, "params must be tracked")],
    ids=["a name nobody has", "no params"],
)
def test_tracking_a_wrong_name_is_an_error_at_once(tracked: set[str], said: str):
    learner = Sgd(learning_rate=0.1, weight_decay=0.0, momentum=0.0)
    with pytest.raises(ValueError, match=said):
        tune_while_training(
            training=from_loss(loss_with_l2),
            validation_loss=squared_loss,
            hyperparameters={},
            learned={"learning_rate": POSITIVE},
            inner=learner,
            through_training=Rtrl(),
            tracked=tracked,
            outer=learner,
        )


def test_tracking_the_inner_influence_makes_the_hypergradient_exact_when_memory_goes_on():
    first, second, held_out = windows()
    tiny, width = 1e-7, 1e-4

    def two_steps(tracked: set[str], scale: float, outer_rate: float) -> tuple[jax.Array, jax.Array, jax.Array]:
        def scaled_step(params: PyTree, hyperparameters, memory: jax.Array, now: PyTree, key: jax.Array):
            memory, loss = rnn_step(params, {}, memory, now, key)
            return memory, hyperparameters["scale"] * loss

        tuner = tune_while_training(
            training=replace(rnn(Rtrl(), GoesOn()), step=scaled_step),
            validation_loss=lambda params, window: rnn_loss(params, [window], same, lambda memory, h0: h0),
            hyperparameters={"scale": scale},
            learned={"scale": Range(low=-jnp.inf, high=jnp.inf)},
            inner=Sgd(learning_rate=0.5, weight_decay=0.0, momentum=0.0),
            through_training=Rtrl(),
            tracked=tracked,
            outer=Sgd(learning_rate=outer_rate, weight_decay=0.0, momentum=0.0),
        )
        after_one, _ = tuner.step(tuner.init(RNN_PARAMS, KEY), first, held_out)
        after_two, _ = tuner.step(after_one, second, held_out)
        after_three, logs = tuner.step(after_two, first, held_out)
        return logs["validation_loss"], after_two.hyperparameters["scale"], after_three.hyperparameters["scale"]

    everything = {"params", "memory", "through_time"}
    higher, _, _ = two_steps(everything, 1.5 + width, 0.0)
    lower, _, _ = two_steps(everything, 1.5 - width, 0.0)
    true = (higher - lower) / (2 * width)

    def hypergradient(tracked: set[str]) -> jax.Array:
        _, before, after = two_steps(tracked, 1.5, tiny)
        return (before - after) / tiny

    assert jnp.allclose(hypergradient(everything), true, rtol=1e-4)
    assert not jnp.allclose(hypergradient({"params", "memory"}), true, rtol=1e-3)


@pytest.mark.parametrize("module", [models, trainers], ids=["models", "trainers"])
def test_the_examples_in_the_help_texts_run(module):
    failed, tried = doctest.testmod(module)
    assert tried > 0
    assert failed == 0
