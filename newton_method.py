"""newton_method.py
====================

This module provides an implementation of Newton's method (also called the
Newton–Raphson method) for finding numerical approximations to the roots of a
real-valued function.

The implementation is designed to be:

* **Well documented** – every public function contains a detailed docstring
  explaining the parameters, return values, and behaviour.
* **Reusable** – the code is written as pure Python functions that can be
  imported into scripts, Jupyter notebooks, or other applications.
* **Safe** – the algorithm validates inputs and raises helpful exceptions when
  convergence is not achieved within a given number of iterations.

Example
-------

The snippet below shows how to approximate the square root of two using
Newton's method by finding a root of ``f(x) = x^2 - 2``::

    >>> from newton_method import newton
    >>> def f(x):
    ...     return x ** 2 - 2
    ...
    >>> def f_prime(x):
    ...     return 2 * x
    ...
    >>> approximation = newton(f, f_prime, initial_guess=1.0)
    >>> round(approximation, 6)
    1.414214

The module also exposes a convenience function, :func:`sqrt`, that uses the
general Newton solver to compute square roots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Sequence


Number = float
"""Alias used for readability when dealing with real-valued numbers."""


@dataclass(frozen=True)
class IterationRecord:
    """Represents a single iteration of the Newton's method algorithm.

    Attributes
    ----------
    iteration: int
        The 0-based index of the iteration.
    estimate: Number
        The current approximation of the root after this iteration.
    residual: Number
        The absolute value of the function evaluated at ``estimate``.
    delta: Number
        The absolute change between the current and previous estimate.
    """

    iteration: int
    estimate: Number
    residual: Number
    delta: Number


def newton(
    function: Callable[[Number], Number],
    derivative: Callable[[Number], Number],
    *,
    initial_guess: Number,
    tolerance: Number = 1e-10,
    max_iterations: int = 100,
    record_iterations: bool = False,
) -> Number | tuple[Number, List[IterationRecord]]:
    """Approximate a root of ``function`` using Newton's method.

    Parameters
    ----------
    function:
        The real-valued function whose root is to be approximated. The type
        annotation ``Callable[[Number], Number]`` indicates that the callable
        must accept a single real number (``Number``) argument and return a
        real number in response.
    derivative:
        The derivative of ``function``. The algorithm requires that the
        derivative is continuous and non-zero in the neighbourhood of the root.
    initial_guess:
        The starting point for the iterative process.
    tolerance:
        The acceptable absolute error for convergence. Once both the residual
        and the change between successive estimates fall below this threshold
        the algorithm terminates.
    max_iterations:
        The maximum number of iterations to perform before giving up. If the
        method fails to converge within this limit a :class:`RuntimeError` is
        raised.
    record_iterations:
        If ``True`` the function returns a tuple containing the final
        approximation and a list of :class:`IterationRecord` instances
        describing each iteration.

    Returns
    -------
    Number or tuple of (Number, List[IterationRecord])
        The final approximation. When ``record_iterations`` is ``True`` the
        result also includes the per-iteration diagnostic data.

    Raises
    ------
    ValueError
        If ``max_iterations`` is not positive or ``tolerance`` is negative.
    ZeroDivisionError
        If the derivative evaluates to zero during the iterative process.
    RuntimeError
        If the method fails to converge within ``max_iterations`` iterations.

    Notes
    -----
    Newton's method has quadratic convergence near the root when the initial
    guess is close and the derivative is non-zero. However, poor initial
    guesses or functions with zero derivatives can lead to divergence.

    Examples
    --------
    >>> def f(x):
    ...     return x ** 3 - 1
    >>> def f_prime(x):
    ...     return 3 * x ** 2
    >>> newton(f, f_prime, initial_guess=1.5)
    1.0
    >>> newton(lambda x: x ** 2, lambda x: 2 * x, initial_guess=0.0)
    Traceback (most recent call last):
    ...
    ZeroDivisionError: Derivative evaluated to zero; Newton's method cannot continue.
    """

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    current = float(initial_guess)
    history: List[IterationRecord] = []

    for iteration in range(max_iterations):
        value = function(current)
        deriv = derivative(current)

        if deriv == 0:
            raise ZeroDivisionError(
                "Derivative evaluated to zero; Newton's method cannot continue."
            )

        next_estimate = current - value / deriv
        residual = abs(value)
        delta = abs(next_estimate - current)

        if record_iterations:
            history.append(
                IterationRecord(
                    iteration=iteration,
                    estimate=next_estimate,
                    residual=residual,
                    delta=delta,
                )
            )

        if residual <= tolerance and delta <= tolerance:
            return (next_estimate, history) if record_iterations else next_estimate

        current = next_estimate

    raise RuntimeError(
        f"Newton's method did not converge within {max_iterations} iterations."
    )


def sqrt(value: Number, *, tolerance: Number = 1e-12) -> Number:
    """Compute the square root of ``value`` using Newton's method.

    Parameters
    ----------
    value:
        The number whose square root is desired. The function only accepts
        non-negative inputs.
    tolerance:
        Convergence threshold passed to :func:`newton`. A tighter tolerance
        yields a more precise result but may require more iterations.

    Returns
    -------
    Number
        The square root of ``value``.

    Raises
    ------
    ValueError
        If ``value`` is negative.

    Examples
    --------
    >>> sqrt(9)
    3.0
    >>> round(sqrt(2), 6)
    1.414214
    """

    if value < 0:
        raise ValueError("square root is not defined for negative numbers")

    if value == 0:
        return 0.0

    def function(x: Number) -> Number:
        return x * x - value

    def derivative(x: Number) -> Number:
        return 2 * x

    return newton(function, derivative, initial_guess=value / 2 or 1.0, tolerance=tolerance)


def iterates_from_history(history: Sequence[IterationRecord]) -> Iterable[Number]:
    """Return only the sequence of estimates from an iteration history.

    This helper is useful when the caller needs just the approximate root
    values while still retaining access to the full diagnostic information.

    Parameters
    ----------
    history:
        The :class:`IterationRecord` instances produced by :func:`newton`
        when ``record_iterations`` is ``True``.

    Yields
    ------
    Number
        Each estimate encountered during the iteration process.
    """

    for record in history:
        yield record.estimate


__all__ = ["IterationRecord", "newton", "sqrt", "iterates_from_history"]
