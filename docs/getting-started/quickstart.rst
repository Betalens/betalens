快速上手
========

先完成 :doc:`installation`。只使用 Python API 时无需安装 UI 或 DB Manager。
核心能力分别见 :doc:`../guide/datafeed`、:doc:`../guide/factor`、:doc:`../guide/backtest` 和 :doc:`../guide/analyst`。

研究脚本、完整因子 YAML 及数据输入声明位于独立研究仓库。
因子脚本在对应环境中使用 ``--config PATH`` 运行，导入脚本本身不会执行回测。
具体输入字段必须满足研究查询合同，建好数据库表不等于已有完整回测数据。

已有归档可以直接通过核心离线看板只读查看，详见 :doc:`installation`。
