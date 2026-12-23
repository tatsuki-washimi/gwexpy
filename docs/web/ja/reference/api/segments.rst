セグメント (Segments)
=====================

**安定性:** 安定

.. currentmodule:: gwexpy.segments

データ品質フラグ、アクティブ/非アクティブ区間などの、時間セグメント管理のためのクラスとユーティリティ。

``StateVector.to_dqflags()`` はリストではなく、ビット名をキーとする ``DataQualityDict`` を返します。各 ``DataQualityFlag`` の ``active`` は、真の標本が続く区間を半開区間の GPS セグメント ``[start, end)`` で持ち、``known`` は StateVector の全期間です。``bits`` が既定の場合、名前が ``None`` のビットは含まれません。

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
