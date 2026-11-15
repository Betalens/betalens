项目全景
========

Betalens 使用四个独立仓库。核心提供通用研究、回测、评价及实验归档接口；
研究仓库提供具体因子和挖掘配置提供器；Dashboard 通过显式研究目录加载执行入口；
DB Manager 独立维护数据采集、结构和审计，不导入研究层。

核心包中的 ``analyst.presentation`` 提供在线与离线共用的结果转换。
两套前端源码在 Dashboard 仓库内共用组件，离线构建资源按固定来源提交到核心。
核心构建不访问私有仓库。

所有 Python 组件分别维护依赖与环境。研究脚本从已安装的 ``betalens`` 包使用核心接口。
``BETALENS_FACTOR_ROOT`` 指定研究目录，``BETALENS_RUNTIME_DIR`` 指定输出、缓存和实验库。
仓库外的数据库配置和 DB Manager 私有状态目录不因源码拆分而搬移。

具体初始化步骤见 :doc:`installation`。
