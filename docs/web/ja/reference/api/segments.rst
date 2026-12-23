セグメント (Segments)
=====================

**安定性:** 安定

.. currentmodule:: gwexpy.segments

データ品質フラグ、アクティブ/非アクティブ区間などの、時間セグメント管理のためのクラスとユーティリティ。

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

LIGO_LW XML から一部のフラグを読む
----------------------------------

一部のフラグだけを読むには、名前を第2位置引数で渡します:
``DataQualityDict.read(path, ["H1:A:1"], format="ligolw")``。キーワード
``names=`` は結果を絞り込まず、ファイル内のすべてのフラグが返ります。
