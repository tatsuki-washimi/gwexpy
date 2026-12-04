Frequency Series
================

.. currentmodule:: gwexpy.frequencyseries

Overview
--------

.. note::
   Learning path:
   Use this page after the basic ``FrequencySeries`` tutorial or when a fitting/spectral workflow sends you back to the exact API surface.
   For Fourier transform and spectral normalization conventions (including ``ifft()`` for ``mode="transient"``), see :doc:`../../explanation/spectral_conventions`.

.. autosummary::
   :toctree:

   FrequencySeries

FrequencySeries Class
---------------------

.. autoclass:: FrequencySeries
   :no-index:
   :members:
   :undoc-members:
   :inherited-members:
   :show-inheritance:
   :member-order: bysource

   .. rubric:: Methods

   .. autosummary::

      ~FrequencySeries.ifft
      ~FrequencySeries.idct
      ~FrequencySeries.rms
      ~FrequencySeries.abs
      ~FrequencySeries.angle
      ~FrequencySeries.phase
      ~FrequencySeries.filter

Module Contents
---------------

.. automodule:: gwexpy.frequencyseries
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: FrequencySeries

Related notebooks
-----------------

These notebooks demonstrate the API in context:

* :doc:`FrequencySeries basics <../../tutorials/intro_frequencyseries>`
* :doc:`ASD pipeline <../../how-to/segments/segment_asd_pipeline>`
