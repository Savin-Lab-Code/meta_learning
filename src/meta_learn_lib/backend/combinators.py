from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from donotation import do
from pyrsistent import PVector

from ..category import lens as structural
from ..category.lib_types import Proxy
from ..category.lens import Lens, assocR, swap
from ..category.mealy import Mealy
from ..category.paralens import ParaLens
from ..category.writer import Writer, pure
from ..environment.env import HP, Env, Log, Par, St
from ..environment.optimizer import Optimizer
from ..environment.record import join, restrict_keys, split, without_keys
from ..environment.reset_schedule import Always, Flagged, ResetSchedule
from ..environment.shared_gradient import SharedGradient, SummedAfter, SummedInside
from ..lib_types import PRNG
from ..utility.util import filter_scan, zero_cotangent_like
from .autodiff import R, mealy_autodiff, para_autodiff


def reset[X, DX, Y, DY](
    cell: Mealy[Log, Par, Par, St, St, X, DX, Y, DY],
    start: Callable[[Par, PRNG], St],
    to_reset: frozenset[str],
    prng: str,
    schedule: ResetSchedule,
) -> Mealy[Log, Par, Par, St, St, X, DX, Y, DY]:
    merge = cell.step.monoid.mappend
    only_reset = restrict_keys(to_reset)
    without_reset = without_keys(to_reset)

    def restart_state(params: Par, state: St) -> Writer[Log, St]:
        start_key, next_key = jax.random.split(state.prngs[prng])
        started_state = only_reset(start(params, PRNG(start_key)))
        kept_state = without_reset(state)
        match schedule:
            case Always():
                chosen_state = started_state
            case Flagged(name):
                flag = params.data[name]
                carried_state = only_reset(state)
                chosen_state = jax.tree.map(
                    lambda started, carried: jnp.where(flag > 0.5, started, carried),
                    started_state,
                    carried_state,
                )
        restarted_state = merge(kept_state, chosen_state)
        return pure(Proxy[Log](), Env.prngs[prng].set(restarted_state, PRNG(next_key)))

    restart = para_autodiff(restart_state, cell.step.monoid)
    reset_then_step = restart.first(Proxy[tuple[X, DX]]()) >> cell.step
    match schedule:
        case Always():
            forget = R(without_reset)
            return Mealy(reset_then_step.post(forget.first(Proxy[tuple[Y, DY]]())))
        case Flagged():
            return Mealy(reset_then_step)


def scan[X, DX, Y, DY](
    cell: Mealy[Log, Par, Par, St, St, X, DX, Y, DY],
    to_scan: frozenset[str],
    length: int,
) -> Mealy[Log, Par, Par, St, St, X, DX, Y, DY]:
    merge = cell.step.monoid.mappend
    only_scanned = restrict_keys(to_scan)
    without_scanned = without_keys(to_scan)

    def run(
        params_state_xs: tuple[Env, tuple[Env, X]],
    ) -> Writer[Env, tuple[tuple[Env, Y], Callable[[tuple[Env, DY]], Writer[Env, tuple[Env, tuple[Env, DX]]]]]]:
        params, (state, xs) = params_state_xs
        shared_params = without_scanned(params)
        scanned_params = only_scanned(params)

        def forward(step_state: Env, step_params_x: tuple[Env, X]) -> tuple[Env, tuple[Env, Y, PVector[Env]]]:
            step_params, x = step_params_x
            whole_params = merge(shared_params, step_params)
            w = cell.step.arrow.get((whole_params, (step_state, x)))
            next_step_state, y = w.value
            return next_step_state, (step_state, y, w.log)

        final_state, (step_states, ys, logs) = filter_scan(forward, state, (scanned_params, xs), length)

        def backward(grads: tuple[Env, DY]) -> Writer[Env, tuple[Env, tuple[Env, DX]]]:
            grad_final_state, grad_ys = grads

            def reverse(
                acc: tuple[Env, Env],
                step: tuple[Env, tuple[Env, X], DY],
            ) -> tuple[tuple[Env, Env], tuple[Env, DX, PVector[Env]]]:
                grad_next_step_state, grad_shared_params_so_far = acc
                step_state, (step_params, x), grad_y = step
                whole_params = merge(shared_params, step_params)
                bw = cell.step.arrow.set((whole_params, (step_state, x)), (grad_next_step_state, grad_y))
                grad_whole_params, (grad_step_state, grad_x) = bw.value
                grad_shared_params_step = without_scanned(grad_whole_params)
                grad_shared_params_sum = merge(grad_shared_params_so_far, grad_shared_params_step)
                grad_step_params = only_scanned(grad_whole_params)
                return (grad_step_state, grad_shared_params_sum), (grad_step_params, grad_x, bw.log)

            (grad_state, grad_shared_params), (grad_scanned_params, grad_xs, backward_logs) = filter_scan(
                reverse,
                (grad_final_state, zero_cotangent_like(shared_params)),
                (step_states, (scanned_params, xs), grad_ys),
                length,
                True,
            )
            grad_params = merge(grad_shared_params, grad_scanned_params)
            return Writer((grad_params, (grad_state, grad_xs)), backward_logs)

        return Writer(((final_state, ys), backward), logs)

    return Mealy(ParaLens(Lens(run), cell.step.monoid))


def borrow[X, DX, Y, DY](
    body: Mealy[Log, Par, Par, St, St, X, DX, Y, DY],
    names: frozenset[str],
) -> Mealy[Log, Par, Par, St, St, X, DX, Y, DY]:
    merge = body.step.monoid.mappend
    only_borrowed = restrict_keys(names)
    without_borrowed = without_keys(names)

    @do()
    def run(params_state_x: tuple[Par, tuple[St, X]]):
        params, (state, x) = params_state_x
        borrowed = only_borrowed(state)
        body_params = merge(without_borrowed(params), borrowed)
        body_state = without_borrowed(state)
        (next_body_state, y), body_backward = yield from body.step.arrow.run((body_params, (body_state, x)))

        @do()
        def backward(grads: tuple[St, DY]):
            grad_next_state, grad_y = grads
            grad_next_body_state = without_borrowed(grad_next_state)
            grad_body_params, (grad_body_state, grad_x) = yield from body_backward((grad_next_body_state, grad_y))
            grad_borrowed = merge(only_borrowed(grad_body_params), only_borrowed(grad_next_state))
            grad_params = without_borrowed(grad_body_params)
            grad_state = merge(grad_body_state, grad_borrowed)
            return pure(Proxy[Log](), (grad_params, (grad_state, grad_x)))

        next_state = merge(next_body_state, borrowed)
        return pure(Proxy[Log](), ((next_state, y), backward))

    return Mealy(ParaLens(Lens(run), body.step.monoid))


def learn[X, DX, Y](
    opt: Optimizer,
    body: Mealy[Log, Par, Par, St, St, X, DX, Y, Y],
) -> Mealy[Log, HP, HP, Par, Par, X, X, Y, Y]:
    monoid = body.step.monoid
    reparam = (
        split(opt.state, monoid)
        >> structural.copy(Proxy[tuple[Env, Env, Env]](), monoid.mappend).second(Proxy[tuple[Env, Env]]())
        >> assocR(Proxy[tuple[Env, Env, Env, Env, Env, Env, Env]]())
        >> swap(Proxy[tuple[Env, Env, Env, Env, Env]]()).first(Proxy[tuple[Env, Env]]())
        >> opt.reparam.arrow.first(Proxy[tuple[Env, Env]]())
        >> join(opt.targets, monoid)
    )
    optimised = body.step.reparam(reparam, monoid)

    @do()
    def transition(r: HP, zs: Par, x: X):
        z, s = restrict_keys(opt.state)(zs), without_keys(opt.state)(zs)
        (s_next, y), backward = yield from optimised.arrow.run((monoid.mappend(z, without_keys(opt.state)(r)), (s, x)))
        dq, _ = yield from backward((zero_cotangent_like(s_next), zero_cotangent_like(y)))
        zs_next = monoid.mappend(restrict_keys(opt.state)(dq), s_next)
        return pure(Proxy[Log](), (zs_next, y))

    return mealy_autodiff(transition, monoid)


def batch[X, DX, Y, DY](
    cell: Mealy[Log, Par, Par, St, St, X, DX, Y, DY],
    to_map: frozenset[str],
    size: int,
    shared_gradient: SharedGradient,
) -> Mealy[Log, Par, Par, St, St, X, DX, Y, DY]:
    merge = cell.step.monoid.mappend
    only_mapped = restrict_keys(to_map)
    without_mapped = without_keys(to_map)

    def run(
        params_state_xs: tuple[Env, tuple[Env, X]],
    ) -> Writer[Env, tuple[tuple[Env, Y], Callable[[tuple[Env, DY]], Writer[Env, tuple[Env, tuple[Env, DX]]]]]]:
        params, (state, xs) = params_state_xs
        shared_params = without_mapped(params)
        mapped_params = only_mapped(params)
        shared_state = without_mapped(state)
        mapped_state = only_mapped(state)

        def forward(member_params: Env, member_state: Env, x: X) -> tuple[Env, Writer[Env, tuple[Env, Y]]]:
            whole_params = merge(shared_params, member_params)
            whole_state = merge(shared_state, member_state)
            w = cell.step.arrow.get((whole_params, (whole_state, x)))
            next_state, y = w.value
            next_shared_state = without_mapped(next_state)
            next_member_state = only_mapped(next_state)
            return next_shared_state, Writer((next_member_state, y), w.log)

        def reverse(
            member_params: Env,
            member_state: Env,
            x: X,
            grad_next_state: Env,
            grad_y: DY,
        ) -> Writer[Env, tuple[Env, tuple[Env, DX]]]:
            whole_params = merge(shared_params, member_params)
            whole_state = merge(shared_state, member_state)
            return cell.step.arrow.set((whole_params, (whole_state, x)), (grad_next_state, grad_y))

        next_shared_state, w = eqx.filter_vmap(
            forward,
            axis_size=size,
            out_axes=(None, eqx.if_array(0)),
        )(
            mapped_params,
            mapped_state,
            xs,
        )
        next_mapped_state, ys = w.value

        def backward(grads: tuple[Env, DY]) -> Writer[Env, tuple[Env, tuple[Env, DX]]]:
            grad_next_state, grad_ys = grads
            grad_next_shared_state = without_mapped(grad_next_state)
            grad_next_mapped_state = only_mapped(grad_next_state)
            # Because the shared gradient is broadcasted in the pullback, we will double count when we sum the mapped gradients. So we preemptively divide.
            grad_next_shared_state_per_member = jax.tree.map(
                lambda a: jnp.broadcast_to(a / size, (size, *a.shape)),
                eqx.filter(grad_next_shared_state, eqx.is_inexact_array),
            )
            grad_next_state_per_member = merge(grad_next_mapped_state, grad_next_shared_state_per_member)
            match shared_gradient:
                case SummedAfter():
                    bw = eqx.filter_vmap(reverse, axis_size=size)(
                        mapped_params,
                        mapped_state,
                        xs,
                        grad_next_state_per_member,
                        grad_ys,
                    )
                    grad_params_per_member, (grad_state_per_member, grad_xs) = bw.value
                    grad_shared_params = jax.tree.map(lambda a: a.sum(0), without_mapped(grad_params_per_member))
                    grad_mapped_params = only_mapped(grad_params_per_member)
                    grad_shared_state = jax.tree.map(lambda a: a.sum(0), without_mapped(grad_state_per_member))
                    grad_mapped_state = only_mapped(grad_state_per_member)
                case SummedInside():

                    def reverse_mapped(
                        member_params: Env,
                        member_state: Env,
                        x: X,
                        credit_state: Env,
                        credit_y: DY,
                    ) -> Writer[Env, tuple[Env, tuple[Env, DX]]]:
                        pulled = reverse(member_params, member_state, x, credit_state, credit_y)
                        pulled_params, (pulled_state, pulled_x) = pulled.value
                        return Writer((only_mapped(pulled_params), (only_mapped(pulled_state), pulled_x)), pulled.log)

                    bw = eqx.filter_vmap(reverse_mapped, axis_size=size)(
                        mapped_params,
                        mapped_state,
                        xs,
                        grad_next_state_per_member,
                        grad_ys,
                    )
                    grad_mapped_params, (grad_mapped_state, grad_xs) = bw.value

                    def push_member(
                        member_params: Env,
                        member_state: Env,
                        x: X,
                        like_state: Env,
                        like_y: DY,
                        delta_shared: tuple[Env, Env],
                    ) -> tuple[Env, DY]:
                        def pull_shared(credit: tuple[Env, DY]) -> tuple[Env, Env]:
                            credit_state, credit_y = credit
                            pulled = reverse(member_params, member_state, x, credit_state, credit_y)
                            pulled_params, (pulled_state, _) = pulled.value
                            return without_mapped(pulled_params), without_mapped(pulled_state)

                        (delta_member,) = jax.linear_transpose(pull_shared, (like_state, like_y))(delta_shared)
                        return delta_member

                    def push_shared(delta_shared: tuple[Env, Env]) -> tuple[Env, DY]:
                        per_member = eqx.if_array(0)
                        return eqx.filter_vmap(
                            push_member,
                            in_axes=(per_member, per_member, per_member, per_member, per_member, None),
                            axis_size=size,
                        )(
                            mapped_params,
                            mapped_state,
                            xs,
                            grad_next_state_per_member,
                            grad_ys,
                            delta_shared,
                        )

                    pull_all = jax.linear_transpose(push_shared, zero_cotangent_like((shared_params, shared_state)))
                    ((grad_shared_params, grad_shared_state),) = pull_all((grad_next_state_per_member, grad_ys))
            grad_params = merge(grad_shared_params, grad_mapped_params)
            grad_state = merge(grad_shared_state, grad_mapped_state)
            return Writer((grad_params, (grad_state, grad_xs)), bw.log)

        next_state = merge(next_mapped_state, next_shared_state)
        return Writer(((next_state, ys), backward), w.log)

    return Mealy(ParaLens(Lens(run), cell.step.monoid))
