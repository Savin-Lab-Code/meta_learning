import contextlib
import itertools
import zlib
from collections.abc import Callable
from dataclasses import dataclass, replace
import equinox as eqx
import grain
import jax
import jax.numpy as jnp
import numpy as np

from ..data.streams import DataStream, dataloader
from ..environment.env import Env
from ..environment.record import fold, recordwise
from ..language.build import build
from ..language.init import init_and_start
from ..language.layout import layout
from ..language.term import Term
from ..lib_types import PRNG
from ..utility.util import fold_in
from .checkpoints import Checkpoint, Checkpoints, StartingFrom, latest, save
from ..logs.logs import Logging, LogTo, Scalars, table_of, under
from ..reports.reports import Reporter, report


@dataclass(frozen=True)
class Sampler:
    program: Term[tuple[()], tuple[()]]
    streams: tuple[DataStream, ...]
    every: int
    new_draws_each_time: bool
    reporter: Reporter


@dataclass(frozen=True)
class Experiment[Y]:
    program: Term[tuple[()], Y]
    streams: tuple[DataStream, ...]
    root: str
    steps_per_call: int
    calls: int
    global_seed: int
    parameter_seed: int
    loader_seed: int
    prefetch_buffer_size: int
    loader_workers: int
    must_stay_finite: frozenset[str]
    checkpoint_every: int
    checkpoint_root: str
    log_every: int
    log_title: str
    logs: tuple[LogTo, ...]
    samplers: tuple[Sampler, ...]


@dataclass(frozen=True)
class Trial[Y, Z]:
    training: Experiment[Y]
    evaluation: Experiment[Z]


def looped[Y](experiment: Experiment[Y]) -> Term[tuple[()], Y]:
    return experiment.program.scan(to_scan=frozenset(layout(experiment.program)), length=experiment.steps_per_call)


def prepared[Y](experiment: Experiment[Y]) -> tuple[Env, Env, grain.IterDataset[Env]]:
    parameter_seed = fold_in(experiment.global_seed, zlib.crc32(b"parameters"), experiment.parameter_seed)
    whole = looped(experiment)
    parameters, start_state = init_and_start(whole, PRNG(jax.random.key(parameter_seed)))
    loader = dataloader(
        layouts=layout(whole),
        streams=experiment.streams,
        root=experiment.root,
        global_seed=experiment.global_seed,
        loader_seed=experiment.loader_seed,
        workers=experiment.loader_workers,
    )
    return parameters, start_state, loader


def started[Y](
    experiment: Experiment[Y],
    checkpoints: Checkpoints,
    start_state: Env,
    loader: grain.IterDataset[Env],
) -> tuple[Checkpoint, grain.DatasetIterator[Env]]:
    calls = iter(loader)
    stream = grain.experimental.ThreadPrefetchDatasetIterator(
        calls,
        prefetch_buffer_size=experiment.prefetch_buffer_size,
    )
    fresh = Checkpoint(state=start_state, loader_position=stream.get_state(), calls_done=0)
    begin = latest(checkpoints, fresh)
    stream.set_state(begin.loader_position)
    calls.start_prefetch()
    if begin.calls_done > 0:
        print(f"Resumed from checkpoint at call {begin.calls_done}.")
    return begin, stream


def compile_aot[Y](
    experiment: Experiment[Y],
    parameters: Env,
    state: Env,
    data: Env,
) -> Callable[[Env, Env, Env], tuple[Env, Env]]:
    machine = build(looped(experiment))

    def one_call(parameters: Env, state: Env, data: Env) -> tuple[Env, Env]:
        result = machine.step.arrow.run((recordwise().mappend(parameters, data), (state, ())))
        (next_state, _), _ = result.value
        return next_state, fold(result.log)

    return eqx.filter_jit(one_call, donate="all-except-first").lower(parameters, state, data).compile()


def run[Y](experiment: Experiment[Y], checkpoints: Checkpoints, logging: Logging) -> Env:
    parameters, start_state, loader = prepared(experiment)
    begin, stream = started(experiment, checkpoints, start_state, loader)
    first_data = next(stream)
    compiled = compile_aot(experiment, parameters, begin.state, first_data)

    def side_program(sampler: Sampler, global_seed: int) -> Experiment[Y]:
        return replace(
            experiment,
            program=sampler.program,
            streams=sampler.streams,
            steps_per_call=1,
            calls=1,
            global_seed=global_seed,
            loader_workers=0,
            checkpoint_every=0,
            samplers=(),
        )

    def compile_sampler(
        sampler: Sampler,
        same_draws: tuple[Env, Env, grain.IterDataset[Env]],
    ) -> Callable[[Env, Env, Env], tuple[Env, Env]]:
        alone = side_program(sampler, experiment.global_seed)
        side_parameters, side_start, side_loader = same_draws
        side_begin, side_stream = started(alone, StartingFrom(state=begin.state), side_start, side_loader)
        with contextlib.closing(side_stream):
            return compile_aot(alone, side_parameters, side_begin.state, next(side_stream))

    def sample(
        sampler: Sampler,
        compiled_sampler: Callable[[Env, Env, Env], tuple[Env, Env]],
        same_draws: tuple[Env, Env, grain.IterDataset[Env]],
        reached: Checkpoint,
    ) -> None:
        new_draws = fold_in(experiment.global_seed, zlib.crc32(b"sample"), reached.calls_done)
        alone = side_program(sampler, new_draws if sampler.new_draws_each_time else experiment.global_seed)
        side_parameters, side_start, side_loader = prepared(alone) if sampler.new_draws_each_time else same_draws
        side_begin, side_stream = started(alone, StartingFrom(state=reached.state), side_start, side_loader)
        with contextlib.closing(side_stream):
            _, logs = compiled_sampler(side_parameters, side_begin.state, next(side_stream))
        report(sampler.reporter, logs, reached.calls_done * experiment.steps_per_call, logging)

    prepared_samplers = tuple(
        prepared(
            side_program(
                sampler,
                experiment.global_seed,
            )
        )
        for sampler in experiment.samplers
    )
    compiled_samplers = tuple(
        compile_sampler(
            sampler,
            same_draws,
        )
        for sampler, same_draws in zip(experiment.samplers, prepared_samplers)
    )
    reached = begin
    remaining = itertools.islice(itertools.chain([first_data], stream), experiment.calls - begin.calls_done)
    with contextlib.closing(stream):
        for calls_done, data in enumerate(remaining, start=begin.calls_done + 1):
            state, logs = compiled(parameters, reached.state, data)
            reached = Checkpoint(state=state, loader_position=stream.get_state(), calls_done=calls_done)
            first_step = (reached.calls_done - 1) * experiment.steps_per_call
            logging.scalars(table_of(logs, first_step, experiment.log_every))
            if not all(bool(jnp.isfinite(jnp.nanmean(logs.arrays[name]))) for name in experiment.must_stay_finite):
                watched = sorted(experiment.must_stay_finite)
                print(f"[abort] non-finite value in {watched} at call {reached.calls_done}; stopping.")
                break
            if experiment.checkpoint_every > 0 and reached.calls_done % experiment.checkpoint_every == 0:
                logging.flush()
                save(checkpoints, reached)
            for sampler, compiled_sampler, same_draws in zip(experiment.samplers, compiled_samplers, prepared_samplers):
                if reached.calls_done % sampler.every == 0:
                    sample(sampler, compiled_sampler, same_draws, reached)
    return reached.state


def evaluate[Y](experiment: Experiment[Y], trained: Env, logging: Logging) -> Scalars:
    tables: list[Scalars] = []
    per_step = under("eval/", logging)

    def keep_and_pass_on(table: Scalars) -> None:
        tables.append(table)
        per_step.scalars(table)

    run(
        experiment,
        StartingFrom(state=trained),
        Logging(scalars=keep_and_pass_on, picture=per_step.picture, flush=logging.flush),
    )
    means = Scalars(
        iterations=tables[-1].iterations[-1:],
        values={label: np.array([np.nanmean([table.values[label] for table in tables])]) for label in tables[0].values},
    )
    under("eval_accumulated/", logging).scalars(means)
    return means
