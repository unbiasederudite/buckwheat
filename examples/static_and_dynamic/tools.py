"""The functions of the calculator's Tools."""

# The model sees a function's name, type hints and the first paragraph of its docstring.


def add(a: float, b: float) -> float:
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.

    Returns:
        Their sum.
    """
    return a + b


def subtract(a: float, b: float) -> float:
    """Subtract the second number from the first.

    Args:
        a: The first number.
        b: The second number.

    Returns:
        The difference.
    """
    return a - b


def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a: The first number.
        b: The second number.

    Returns:
        Their product.
    """
    return a * b


def divide(a: float, b: float) -> float:
    """Divide the first number by the second.

    Args:
        a: The first number.
        b: The second number.

    Returns:
        The quotient.

    Raises:
        ZeroDivisionError: If the second number is zero.
    """
    return a / b
