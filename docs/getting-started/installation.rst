安装与独立工作目录
==================

Python 最低为 3.10，推荐 3.11；前端使用 Node.js 22。以下命令使用 uv 管理 Python 环境。

仅安装核心
----------

.. code-block:: bash

   git clone https://github.com/Janiszzz/betalens.git
   cd betalens
   uv sync --python 3.11 --extra full --extra test --extra docs
   uv run python -c "import betalens; print(betalens.__version__)"

四仓库开发环境
--------------

先完成 GitHub 登录和 Git 凭据配置，再在普通工作目录中分别克隆四个仓库：

.. code-block:: bash

   git clone https://github.com/Janiszzz/betalens.git
   git clone https://github.com/Janiszzz/betalens-db-manager.git
   git clone https://github.com/Janiszzz/betalens-factor.git
   git clone https://github.com/Janiszzz/betalens-dashboard.git
   cd betalens
   uv run --no-project --python 3.11 python scripts/bootstrap_workspace.py --workspace ..

后三个仓库为私有仓库。初始化脚本分别建立四个环境，并输出 Bash 和 PowerShell 环境变量设置命令。
WSL 与 Windows 各自建立环境；虚拟环境不可跨系统复用。

``BETALENS_FACTOR_ROOT`` 指向研究仓库，``BETALENS_RUNTIME_DIR`` 指向工作目录下的 ``runtime``。
YAML 可使用 ``${BETALENS_RUNTIME_DIR}``，其他相对路径按 YAML 目录解析。

数据与凭据
----------

核心查询配置通过 ``BETALENS_CONFIG`` 指向仓库外文件。DB Manager 独立读取其私有环境文件。
安装和迁移源码均不初始化生产数据库、不下载行情、不启用自动更新。
研究查询仍遵循 :doc:`../guide/datafeed` 的数据集与历史可见性合同。

离线看板
--------

.. code-block:: bash

   uv sync --extra experiment-viewer
   uv run python -m betalens.experiments serve --db /absolute/path/experiments.lmdb

打开 ``http://127.0.0.1:8020``。网页及静态资源已经包含在核心 wheel 中。
在线 Dashboard、管理器和研究脚本的命令见各自仓库 README。
