Segments
========

**Stability:** Stable

.. currentmodule:: gwexpy.segments

Classes and utilities for managing time segments (data quality flags, active/inactive intervals).

``StateVector.to_dqflags()`` returns a ``DataQualityDict`` keyed by bit name, not a list. Each ``DataQualityFlag`` in it holds runs of true samples as half-open GPS segments ``[start, end)`` in ``active``, and the full span of the vector in ``known``. With the default ``bits``, bits named ``None`` are skipped.

.. autosummary::
   :toctree: _autosummary

   DataQualityFlag
   DataQualityDict
   Segment
   SegmentList

.. automodule:: gwexpy.segments
   :members:
   :undoc-members:
   :show-inheritance:
