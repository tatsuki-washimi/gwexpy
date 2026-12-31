Table
=====

.. currentmodule:: gwexpy.table

Overview
--------

.. autosummary::
   :toctree:

   SegmentTable
   SegmentCell

SegmentTable Class
------------------

.. autoclass:: gwexpy.table.segment_table.SegmentTable
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

   .. rubric:: Factory Methods

   .. autosummary::

      ~SegmentTable.from_segments
      ~SegmentTable.from_table

   .. rubric:: Column Management

   .. autosummary::

      ~SegmentTable.add_column
      ~SegmentTable.add_series_column

   .. rubric:: Row-wise Processing

   .. autosummary::

      ~SegmentTable.apply
      ~SegmentTable.map
      ~SegmentTable.crop
      ~SegmentTable.asd

   .. rubric:: Selection & Conversion

   .. autosummary::

      ~SegmentTable.select
      ~SegmentTable.fetch
      ~SegmentTable.materialize
      ~SegmentTable.to_pandas
      ~SegmentTable.copy

   .. rubric:: Drawing (Representative APIs)

   .. autosummary::

      ~SegmentTable.segments
      ~SegmentTable.overlay_spectra
      ~SegmentTable.plot
      ~SegmentTable.scatter
      ~SegmentTable.hist
      ~SegmentTable.overlay

SegmentCell Class
-----------------

.. autoclass:: gwexpy.table.segment_cell.SegmentCell
   :members:
   :undoc-members:
   :show-inheritance:

Module Contents
---------------

.. automodule:: gwexpy.table.segment_table
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: SegmentTable, RowProxy
   :no-index:

Related notebooks
-----------------

These notebooks demonstrate the API in context:

* :doc:`Segment analysis pipeline <../../how-to/segments/intro_table>`
* :doc:`Align event catalogs with time series <../../how-to/monitoring/event_catalog_timeseries>`
