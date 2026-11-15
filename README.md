# Betalens

面向量化研究的 Python 框架：数据查询、因子分析、回测、绩效评价、事件研究、稳健性检验和实验归档。

## 安装核心

Python 3.10+，推荐 3.11。使用 uv：

```bash
git clone https://github.com/Janiszzz/betalens.git
cd betalens
uv sync --python 3.11 --extra full --extra test --extra docs
uv run python -c "import betalens; print(betalens.__version__)"
```

数据库凭据放在仓库外，通过 `BETALENS_CONFIG` 指定。安装包不会初始化数据库或下载行情。

## 四个仓库

| 仓库 | 内容 |
| --- | --- |
| [betalens](https://github.com/Janiszzz/betalens) | 核心引擎、归档 API 和随包离线看板资源 |
| [betalens-db-manager](https://github.com/Janiszzz/betalens-db-manager) | 独立采集、校验、入库和审计管理器 |
| [betalens-factor](https://github.com/Janiszzz/betalens-factor) | 因子、模板、研究配置和挖掘适配器 |
| [betalens-dashboard](https://github.com/Janiszzz/betalens-dashboard) | 在线工作台及离线看板前端源码 |

后三个仓库需要相应 GitHub 访问权限。将四个仓库克隆到同一普通目录；该父目录不建立 Git 仓库。
从本仓库执行以下命令，为四个组件分别建立环境并安装前端依赖：

```bash
uv run --no-project --python 3.11 python scripts/bootstrap_workspace.py --workspace ..
```

启动器输出 `BETALENS_FACTOR_ROOT` 和 `BETALENS_RUNTIME_DIR` 的设置命令。组件也可以克隆在不同目录，通过显式配置连接。

## 离线实验看板

```bash
uv sync --extra experiment-viewer
uv run python -m betalens.experiments serve --db /absolute/path/experiments.lmdb
```

浏览器打开 `http://127.0.0.1:8020`。该服务只读已有实验归档，网页资源随核心包提供；安装和构建核心不需要私有 UI 仓库。

## 研究扩展与输出

核心挖掘入口仍是 `betalens.factor.mining.run_mining(parameter_space, performance)`。
Alpha101 的紧凑配置由研究仓库提供的 `betalens.mining.config_resolvers` 插件展开；通用挖掘不依赖研究仓库。
`module_search_paths` 显式声明相对于参数 YAML 的适配器目录。

配置支持 `${BETALENS_RUNTIME_DIR}`；未设置环境变量时，使用平台用户状态目录。
普通相对路径仍相对于 YAML 所在目录。运行数据、凭据和个人研究产物不进入源码仓库。

## 验证和文档

```bash
uv run pytest tests -q
uv run python scripts/verify_viewer.py
uv run python -m sphinx -b html -n -W --keep-going docs docs/_build/html
```

[完整安装说明](docs/getting-started/installation.rst) · [项目结构](docs/getting-started/project-overview.rst) · [MIT 许可证](LICENSE)
