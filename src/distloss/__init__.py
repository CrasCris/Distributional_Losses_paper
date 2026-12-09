"""distloss: distributional distillation losses (TOR, Batch-KL, GR-KL) for ~1,000-parameter forecasting students,
trained and forecasting as in Takamoto et al. (2020).

Import order note. In the environment the experiments were run with (Windows, PyTorch 2.7.1), importing numpy
before torch could end in an access violation inside torch. Every module of this package that needs torch imports
it before numpy.
"""

__version__ = "1.0.0"
