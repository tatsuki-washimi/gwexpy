Segments
========

.. currentmodule:: gwexpy.segments

Classes and utilities for managing time segments (data quality flags, active/inactive intervals).

``StateVector.to_dqflags()`` returns a ``DataQualityDict`` keyed by bit name, not a list. Each ``DataQualityFlag`` in it holds runs of true samples as half-open GPS segments ``[start, end)`` in ``active``, and the full span of the vector in ``known``. With the default ``bits``, bits named ``None`` are skipped.

.. autosummary::
   :toctree:

   DataQualityFlag
   DataQualityDict
   Segment
   SegmentList

.. automodule:: gwexpy.segments
   :members:
   :undoc-members:
   :show-inheritance:
   :no-index:

Related notebooks
-----------------

These notebooks demonstrate the API in context:

* :doc:`SegmentTable basics <../../how-to/segments/intro_segment_table>`
* :doc:`Event-synchronized analysis <../../how-to/case-studies/case_segment_analysis>`
