"""Shared field validation and reference interpolation for hardware loaders."""

from bisect import bisect_left


def _interval(points, coordinate):
    if coordinate < points[0] or coordinate > points[-1]:
        raise ValueError(
            f"interpolation coordinate {coordinate} is outside the measured "
            f"range [{points[0]}, {points[-1]}]")
    # Use the interval ending at an exact grid point, including the
    # endpoint arithmetic of the original interpolation formula.
    upper = bisect_left(points, coordinate, 1)
    lower = upper - 1
    span = points[upper] - points[lower]
    fraction = (coordinate - points[lower]) / span
    return lower, upper, fraction


def linear_interpolate(points, values, coordinate):
    lower, upper, fraction = _interval(points, coordinate)
    return values[lower] + fraction * (values[upper] - values[lower])


def interpolate_grid(columns, rows, values_by_row, x, y):
    """Evaluate the two bracketing rows on the same column interval."""
    left, right, fraction = _interval(columns, x)
    lower, upper, row_fraction = _interval(rows, y)
    a = values_by_row[rows[lower]]
    b = values_by_row[rows[upper]]
    low = a[left] + fraction * (a[right] - a[left])
    high = b[left] + fraction * (b[right] - b[left])
    return low + row_fraction * (high - low)


def require_exact_fields(section, values, expected):
    missing = expected - set(values)
    unknown = set(values) - expected
    if missing or unknown:
        raise ValueError(
            f"{section} schema mismatch: missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}")
