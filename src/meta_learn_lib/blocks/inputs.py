import jax

from ..language.term import Term
from ..library.layers import source
from ..library.wiring import reshape


def flat_image(name: str, image_shape: tuple[int, ...], pixels: int) -> Term[tuple[()], jax.Array]:
    return source(name=name, shape=image_shape) >> reshape((pixels,))
