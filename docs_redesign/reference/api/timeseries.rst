Time Series
===========

.. currentmodule:: gwexpy.timeseries

Overview
--------

.. note::
   For the mathematical definitions, units, and normalization conventions of
   ``fft()`` (including ``mode="transient"``), ``psd()``, ``asd()``, ``csd()``,
   and ``transfer_function()``, see :doc:`../../explanation/spectral_conventions`.

.. autosummary::
   :toctree:

   TimeSeries

TimeSeries Class
----------------

.. autoclass:: TimeSeries
   :no-index:
   :members:
   :undoc-members:
   :inherited-members:
   :show-inheritance:
   :member-order: bysource

   .. rubric:: Methods

   .. autosummary::

      ~TimeSeries.fft
      ~TimeSeries.rfft
      ~TimeSeries.psd
      ~TimeSeries.asd
      ~TimeSeries.csd
      ~TimeSeries.spectrogram
      ~TimeSeries.coherence
      ~TimeSeries.filter
      ~TimeSeries.resample
      ~TimeSeries.detrend
      ~TimeSeries.cepstrum
      ~TimeSeries.cwt
      ~TimeSeries.dct
      ~TimeSeries.emd
      ~TimeSeries.hht
      ~TimeSeries.hilbert_analysis

Module Contents
---------------

.. automodule:: gwexpy.timeseries
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: TimeSeries

Related notebooks
-----------------

These notebooks demonstrate the API in context:

* :doc:`TimeSeries basics <../../tutorials/intro_timeseries>`
* :doc:`Segment analysis pipeline <../../how-to/segments/intro_table>`
