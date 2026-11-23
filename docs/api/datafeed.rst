Datafeed API
============

核心包：:mod:`betalens.datafeed`

业务接口使用当前宽表和可信参考版本表。PG/CH 共享返回合同；
可得时间、完整快照证据、价格口径及待迁移 API 见 :doc:`../guide/datafeed`。

``Datafeed(table_name, ..., backend=..., config_file=..., pit_policy=...)`` 直接使用物理表名。
``metric`` 必须是物理数值字段；无 registry、逻辑数据集和指标别名。
价格口径由表名决定，不再接受 ``adjustment``。默认 research，可显式指定 strict。
日历新增 table_name，默认 trade_calendar；strict 须显式使用 trade_calendar_versions。
query_trade_risks 分别返回上市、ST、停牌的可空标志及假设说明，不决定回测成交。
``query_trade_status_matrix(codes, dates)`` 在停牌参考表上返回可空 Int8 状态矩阵，
兼容逐日及压缩日期段凭证，并在重新核验版本后复用订阅内缓存。
``granularity='day'`` 下，只有交易所开市、证券在上市区间内、没有当日停牌，
且原始日线有可信的有限正收盘价，才返回 ``1``。任何可信的 ``S`` 停牌事件均
返回 ``0``，不论其日内时段是否缺失、完整、部分、开区间或无法解析；上市区间外
返回 ``-1``。默认将已开市但没有有效行情、或缺少参考证据的状态保留为 ``NA``。
可显式传 ``missing_quote_policy='nontradable'``，把完整开市/上市/停牌覆盖下
缺少有效收盘价的证券日推断为不可执行的 ``0``；这只表示严苛回测不成交，不证明
证券当日确实停牌。strict PIT 禁止此推断。``attrs`` 的 ``quote_gap_count``、
``reference_gap_count`` 和 ``nontradable_inference_count`` 记录覆盖及推断情况。
``query_suspension_events(codes, dates, next_open_dates=None)`` 返回来源停牌事件、
原始时间、解析分类、规范化区间和解析问题。跨交易日区间只有提供下一开市日后才
会展开；日级状态仍采用任一 ``S`` 事件即禁止当日成交的严苛策略。
范围、日期、名称和交易日接口支持 ``as_of``。
``query_daily_market(codes=None, start_date=None, end_date=None, metrics=("close",), *, as_of=None, filters=None)``
返回 ``dict[str, pandas.DataFrame]``，每个请求字段对应一张以 ``trade_date`` 为行、
证券代码为列的宽表。单字段和空结果也返回映射。每张面板的 ``attrs`` 保存
``availability_upper``（逐日最晚可得时间）和 ``pit_policy``。
返回轴只包含通过筛选的行情中实际出现的日期和证券；缺失字段值保留为 ``NaN``。
需要完整的交易日历或请求证券范围时，消费方应显式重索引。
用 ``result[metric]`` 获取对应面板；``len(result)`` 表示字段数。
支持股票、基金和指数，供因子、基准与事件研究使用；股票回测执行仍使用配对价格接口。
时序和日期接口支持 ``filters={字段: 标量值}``；四种 nearest 在参数字典中传 ``filters``。
财报必须显式指定 ``statement_type/report_type``；日历默认 ``exchange="SSE"``，无 SHSE 转换。
``run_query/cursor/conn``、旧 SQL 构造函数和 ConfigManager 已移除。
独立查询函数仅接受 Datafeed 订阅实例；行业使用 ``scheme_code/level``。
半年度为 ``H``；偏移接口为 ``trade_periods_offset``，offset 表示交易周期数。

.. automodule:: betalens.datafeed
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

子模块
------

core
~~~~

.. automodule:: betalens.datafeed.core
   :members:
   :undoc-members:
   :show-inheritance:

validation
~~~~~~~~~~

.. automodule:: betalens.datafeed.validation
   :members:
   :undoc-members:
   :show-inheritance:

query
~~~~~

.. automodule:: betalens.datafeed.query
   :members:
   :undoc-members:
   :show-inheritance:

industry
~~~~~~~~

.. automodule:: betalens.datafeed.industry
   :members:
   :undoc-members:
   :show-inheritance:

universe
~~~~~~~~

.. automodule:: betalens.datafeed.universe
   :members:
   :undoc-members:
   :show-inheritance:

config
~~~~~~

.. automodule:: betalens.datafeed.config
   :members:
   :undoc-members:
   :show-inheritance:

错误类型
--------

.. automodule:: betalens.datafeed.contracts
   :members: DatafeedError, SchemaError, PITUnavailableError, VersionConflictError


status
~~~~~~

.. automodule:: betalens.datafeed.status
   :members:

daily
~~~~~

.. automodule:: betalens.datafeed.daily
   :members:
