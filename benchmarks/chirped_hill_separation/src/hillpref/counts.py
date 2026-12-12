"""Separate tallies of geometry evaluations and Hessian-vector products."""


class Counter:
    """Count surface queries.

    A geometry evaluation is one imaginary-time sample of the orbit point.
    A Hessian-vector product is one curvature sample V''(x) (one-dimensional
    directional second derivative). The constant reference operator does not
    increment either tally.
    """

    def __init__(self):
        self.geometry = 0
        self.hvp = 0

    def mark_geometry(self, n=1):
        self.geometry += int(n)

    def mark_hvp(self, n=1):
        self.hvp += int(n)

    def as_dict(self):
        return {"n_geometry": int(self.geometry), "n_hvp": int(self.hvp)}

    def add(self, other):
        self.geometry += other.geometry
        self.hvp += other.hvp
        return self
