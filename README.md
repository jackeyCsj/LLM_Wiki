# LLM Wiki Demo

这是一个基于本地文件系统的 LLM Wiki 演示项目，用来展示以下基础闭环：

1. 将 Markdown、文本、JSON 或 YAML 文件导入工作区；
2. 调用 OpenAI 兼容模型，把来源材料整理成相互链接的 Markdown Wiki；
3. 根据文件哈希和页面来源关系执行增量更新；
4. 检测来源之间的事实或观点冲突；
5. 由用户确认修订内容，并保留结构化冲突记录；
6. 为每个 Wiki 目录生成 L0/L1 语义层，并对 L0/L1/L2 建立本地向量索引；
7. 按目录范围和语义层级检索知识。

本项目不依赖 OpenViking 服务或 VikingBot。向量索引使用 Python 标准库自带的 SQLite，适合验证 LLM Wiki 的核心工作流，但不等同于 OpenViking 的生产级权限、分布式检索、调度和任务系统。

## 环境要求

- Python 3.10 或更高版本；
- 一个兼容 OpenAI Chat Completions API 的模型服务；
- 模型必须支持 JSON Object 输出模式；
- 如需向量检索，需要一个兼容 OpenAI Embeddings API 的服务；
- Windows PowerShell、Linux 和 macOS 均可运行，本文示例以 PowerShell 为主。

项目本身只使用 Python 标准库，没有第三方运行时依赖。

## 安装

进入项目目录并以可编辑模式安装：

```powershell
cd D:\llm_wiki\demo
python -m pip install -e .
```

安装后可以使用以下任一种方式运行：

```powershell
llm-wiki-demo --help
python -m llm_wiki_demo --help
```

## Web 控制台

项目内置基于 React、Mantine 和 Tabler Icons 的本地 Web 控制台。启动命令：

```powershell
cd D:\llm_wiki\demo
python -m llm_wiki_demo serve
```

默认地址是 `http://127.0.0.1:8765/`，程序会自动打开浏览器。若不希望自动打开：

```powershell
python -m llm_wiki_demo serve --no-browser
```

控制台提供：

- 左侧工作区与 L0/L1/L2 虚拟目录树，可单击 Markdown 文件预览；
- 左侧栏可从边缘拖动调整宽度，也可通过顶部图标折叠或展开；宽度和折叠状态保存在浏览器本地；
- 通过表单完成工作区创建、文件入库、Wiki 编译、语义检索和索引重建；
- `find` 结果提供卡片视图和格式化 JSON 视图，展示层级、得分、路径和正文预览；
- 工作区状态、来源数量、语义目录和 SQLite 向量索引状态概览。

Web 控制台只展示并管理项目根目录下的 `workspace/`：

```text
D:\llm_wiki\demo\workspace\<工作区名称>
```

前端创建的新工作区也只能写入该目录的直接子目录，不能通过绝对路径或 `..` 跳出。现有的项目根目录 `workspace_1` 不会显示；如需展示，应将完整工作区目录放到 `workspace/` 下。入库时的材料来源路径仍可在表单中指定。

## 配置模型

实时编译使用以下环境变量：

| 环境变量 | 必填 | 说明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 是 | 模型服务的 API Key |
| `OPENAI_MODEL` | 是 | 请求使用的模型名称 |
| `OPENAI_BASE_URL` | 否 | OpenAI 兼容 API 根地址，默认是 `https://api.openai.com/v1` |
| `LLM_WIKI_EMBEDDING_MODEL` | 检索时是 | embedding 模型名称；未设置时仍生成 L0/L1，但不建立向量索引 |
| `LLM_WIKI_EMBEDDING_BASE_URL` | 否 | embedding API 根地址；未设置时沿用 `OPENAI_BASE_URL` |
| `LLM_WIKI_EMBEDDING_API_KEY` | 否 | embedding API Key；未设置时沿用 `OPENAI_API_KEY` |
| `LLM_WIKI_EMBEDDING_BATCH_SIZE` | 否 | 每次 embedding 请求的文本数量，默认 `20`；不能超过服务商限制 |
| `LLM_WIKI_USER` | 否 | 人工解决冲突时记录的操作者名称 |

推荐在项目根目录创建 `.env`。可以先复制模板：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`：

```dotenv
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=你的 API Key
OPENAI_MODEL=你的模型名称
LLM_WIKI_EMBEDDING_BASE_URL=https://api.openai.com/v1
LLM_WIKI_EMBEDDING_API_KEY=你的 Embedding API Key
LLM_WIKI_EMBEDDING_MODEL=你的 Embedding 模型名称
LLM_WIKI_EMBEDDING_BATCH_SIZE=20
LLM_WIKI_USER=zhangsan
```

聊天模型和 embedding 模型可以来自不同服务。只有 embedding 模型名称必须单独设置；如果 embedding 与聊天模型共用地址和 Key，可以省略 `LLM_WIKI_EMBEDDING_BASE_URL` 和 `LLM_WIKI_EMBEDDING_API_KEY`。

`LLM_WIKI_EMBEDDING_BATCH_SIZE` 必须是正整数。程序默认使用 `20`；如果服务商的单次上限更小，应按服务限制继续调低。系统环境变量优先于 `.env` 中的同名配置。

之后直接运行命令即可，不需要每次在 PowerShell 中重新设置变量。程序会自动按以下顺序读取配置，前面的值优先：

1. 调用代码时显式传入的参数；
2. 当前进程已有的系统环境变量；
3. 当前命令所在目录的 `.env`；
4. Wiki 工作区根目录的 `.env`；
5. Demo 项目根目录的 `.env`。

`.env` 支持空行、`#` 注释、单引号、双引号以及 `export KEY=VALUE` 写法；不进行 `${VAR}` 变量展开。系统环境变量不会被 `.env` 覆盖。模型密钥只用于发起请求，不会写入 Wiki 工作区、manifest 或日志；项目的 `.gitignore` 已忽略 `.env`。

如果更习惯临时环境变量，也仍可在 PowerShell 中使用：

```powershell
$env:OPENAI_API_KEY = "你的 API Key"
$env:OPENAI_MODEL = "你的模型名称"
```

## 快速开始

### 1. 初始化工作区

```powershell
python -m llm_wiki_demo init .\demo-vault
```

该命令会创建 `sources/` 和 `.llm-wiki/` 等基础目录。工作区本身也可以直接作为 Obsidian Vault 打开。

### 2. 导入示例材料

项目自带两份关于生产导出接口的材料，它们对是否需要认证给出了互相矛盾的要求：

```powershell
python -m llm_wiki_demo ingest .\sample-materials `
  --name policy `
  --workspace .\demo-vault
```

`--name` 是来源集的稳定名称。导入后的文件位于 `demo-vault/sources/policy/`，原目录层级会被保留。

支持的文件类型：

- `.md`、`.markdown`
- `.txt`
- `.json`
- `.yaml`、`.yml`

文件必须是 UTF-8 文本；隐藏文件、隐藏目录、二进制文件和不支持的扩展名不会被导入。

### 3. 编译 Wiki

```powershell
python -m llm_wiki_demo compile --workspace .\demo-vault
```

也可以提供本次编译的补充要求：

```powershell
python -m llm_wiki_demo compile `
  --workspace .\demo-vault `
  --instruction "使用中文编写，面向研发和安全团队"
```

编译过程会依次完成：来源主张提取、页面规划、页面起草、来源引用、冲突检测、目录语义生成、向量索引生成和事务写入。模型输出、来源路径、引用行号、Wiki 路径和冲突锚点都会经过程序校验；校验失败时不会推进增量基线。

每个非空 Wiki 目录会生成两份隐藏语义文件：

- `.abstract.md`：L0，最多约 256 字符，用于快速召回；
- `.overview.md`：L1，最多约 4000 字符，用于目录理解和导航；
- 普通知识页面属于 L2，索引时会按 Markdown 章节和长度切块。

目录语义按“叶子目录 → 上级目录 → Wiki 根目录”生成。上级目录使用直接页面摘要和子目录 L0，不会把所有下级全文一次性塞入提示词。

来源没有明确说明适用范围时，主张的 `scope` 会被规范化为 `unspecified`，不会再因为模型返回空字符串而终止编译。它只表示“范围未知”，冲突检测仍需结合两边证据判断，不能据此认定适用范围相同。

如果模型给出的 `statement` 是对来源内容的改写，而不是所标行号中的逐字片段，程序会改用该行号范围内的原文作为证据陈述。这样既不会因为标点、Markdown 强调或轻微改写而中断编译，也不会把未经来源支持的模型措辞带入后续 Wiki；引用空白行或越界行号仍会报错。

起草阶段以正文中的 `[[claim:ID]]` 标记作为实际引用依据。模型返回的 `claim_ids` 只是辅助清单；如果清单比正文多写、少写或顺序不同，程序会自动按正文标记重新计算。正文没有任何引用，或引用了不属于该页面来源的 claim，仍会拒绝编译。

### 4. 查看状态和冲突

```powershell
python -m llm_wiki_demo status --workspace .\demo-vault
python -m llm_wiki_demo conflicts --workspace .\demo-vault
```

只查看某个页面的冲突：

```powershell
python -m llm_wiki_demo conflicts `
  --workspace .\demo-vault `
  --page entity/production-export.md
```

使用 `--json` 可以获得适合脚本处理的 JSON 输出：

```powershell
python -m llm_wiki_demo conflicts --workspace .\demo-vault --json
```

### 5. 人工解决冲突

先从 `conflicts` 输出中取得真实的冲突 ID，例如 `cf_0123456789ab`，再提交修订后的完整句子：

```powershell
python -m llm_wiki_demo resolve `
  --workspace .\demo-vault `
  entity/production-export.md `
  cf_0123456789ab `
  --replacement "生产环境的导出请求必须由已认证用户发起。" `
  --user "zhangsan"
```

注意：

- 页面路径和冲突 ID 必须来自实际输出；
- `--replacement` 必须是单行、非空、带结束标点的完整句子；
- 只会确认指定的冲突，同一句上的其他冲突仍保持原状态；
- 人工确认会记录 `fix_time`、`resolved_by` 和人工修复标记；
- 已确认的句子在后续增量编译中受到保护，模型不能静默改写。

### 6. 语义检索

配置 embedding 后，`compile` 会同时建立 `.llm-wiki/vector-index.sqlite`。例如只检索 `entity/` 目录下的 L0、L1 和 L2：

```powershell
python -m llm_wiki_demo find "生产导出是否需要认证" `
  --workspace .\demo-vault `
  --under entity `
  --level 0,1,2 `
  --limit 10
```

层级含义：

| 层级 | 检索对象 |
| --- | --- |
| `0` | 目录 `.abstract.md` |
| `1` | 目录 `.overview.md` |
| `2` | Wiki 页面分块 |

如果最初编译时没有配置 embedding，或者更换了 embedding 模型，可以在补好配置后执行：

```powershell
python -m llm_wiki_demo reindex --workspace .\demo-vault
```

`reindex` 复用已有 L0/L1，不重新规划或起草 Wiki 页面。查询向量的模型必须与索引模型一致；模型或维度变化时需要重新建索引。

## 更新来源和增量编译

修改原始材料后，重新导入并再次执行 `compile`：

```powershell
python -m llm_wiki_demo ingest .\my-materials `
  --name research `
  --workspace .\demo-vault `
  --overwrite

python -m llm_wiki_demo compile --workspace .\demo-vault
```

两种更新模式的区别：

| 参数 | 行为 |
| --- | --- |
| `--overwrite` | 覆盖本次输入中同名且已变化的文件，不删除来源集中其他文件 |
| `--sync` | 把来源集镜像为本次输入目录，并删除来源集中已不存在的文件 |

`--sync` 会删除工作区中该来源集下缺失的文件，应只在确实需要镜像同步时使用。来源删除不会让 Wiki 页面被自动删除；系统会保留页面并产生人工复核提示。

正常编译只重新规划有来源变化或本地修改的页面。如果需要重新规划所有当前页面：

```powershell
python -m llm_wiki_demo compile --workspace .\demo-vault --force-full
```

## 工作区结构

```text
demo-vault/
├── sources/
│   └── policy/                    # 导入的原始材料
├── .abstract.md                   # Wiki 根目录 L0
├── .overview.md                   # Wiki 根目录 L1
├── index.md                       # Wiki 导航入口
├── entity/
│   ├── .abstract.md               # entity 目录 L0
│   ├── .overview.md               # entity 目录 L1
│   └── production-export.md       # L2 知识页面
├── concept/                       # 概念页面
├── method/                        # 方法页面，按需生成
├── comparison/                    # 对比页面，按需生成
├── analysis/                      # 分析页面，按需生成
└── .llm-wiki/
    ├── manifest.json              # 来源哈希、页面映射、冲突和最近运行状态
    ├── vector-index.sqlite         # L0/L1/L2 本地向量索引
    └── transactions/              # 事务暂存和失败恢复信息
```

每个 Wiki 页面包含：

- `type`、`title`、`description`、`source_ids` 等 frontmatter；
- 与标题一致的一级标题；
- 带真实来源路径和行号范围的引用；
- Sources 列表；
- 唯一的 `CONFLICTS_CONTENT` 尾部注释。

冲突记录采用 11 字段协议：`match_text`、`problem_description`、`reason`、`severity`、`state`、`begin_time`、`fix_plan`、`fix_time`、`resolution_basis`、`conflict_type`、`resolved_by`。

## 数据安全和失败处理

- 来源内容被视为不可信数据，模型提示明确禁止执行材料中的嵌入指令；
- 工作区路径拒绝 `..`、绝对路径、隐藏路径段和越界符号链接；
- 默认单次来源总量上限是 120,000 字符，超限时直接报错，不会截断证据后继续生成；
- 如模型上下文足够，可以显式提高限制：

```powershell
python -m llm_wiki_demo compile `
  --workspace .\demo-vault `
  --max-source-chars 200000
```

- 页面先写入事务目录，全部校验通过后才替换正式文件；
- 页面、目录语义文件、向量索引和 manifest 在同一事务中提交和回滚；
- 写入中途失败时恢复已替换页面，失败运行不会推进来源基线；
- 输入未变化时再次编译会直接返回 `no_changes`，不会重复调用模型。
- embedding 未配置时，L0/L1 仍会生成，manifest 会把向量索引标记为 `stale`；此时 `find` 会要求先执行 `reindex`。

## 命令概览

```text
llm-wiki-demo init <workspace>
llm-wiki-demo ingest <path> --name <source-set> [--workspace <workspace>] [--overwrite|--sync]
llm-wiki-demo compile [--workspace <workspace>] [--instruction <text>] [--force-full]
llm-wiki-demo conflicts [--workspace <workspace>] [--page <wiki-page>]
llm-wiki-demo resolve <wiki-page> <conflict-id> --replacement <sentence>
llm-wiki-demo status [--workspace <workspace>]
llm-wiki-demo reindex [--workspace <workspace>]
llm-wiki-demo find <query> [--workspace <workspace>] [--under <directory>] [--level 0,1,2]
llm-wiki-demo serve [--host 127.0.0.1] [--port 8765] [--no-browser]
```

除 `init` 外，`--workspace` 的默认值是当前目录下的 `./demo-vault`。

## 运行测试

测试使用 Fake LLM，不需要 API Key，也不会调用外部模型：

```powershell
cd D:\llm_wiki\demo
python -m unittest discover -s tests -v
```

测试覆盖文件入库、覆盖与同步、输入超限、路径安全、frontmatter、冲突协议、首次编译、增量更新、无变化短路、人工解决、同句多冲突、L0/L1 生成、旧工作区补建语义层、L2 分块、向量重建、目录范围检索、非法模型输出以及事务失败回滚。

## 当前范围

当前版本重点验证文件入库、增量更新、冲突处理、目录语义层和本地向量检索，不包含：

- Web 管理界面；
- 生产级 ANN 向量数据库、rerank 和完整 RAG 编排；
- PDF、Word、Excel 等文档解析；
- 定时任务和并发异步执行；
- 用户权限与多租户隔离；
- 自动标题提及链接和交互式知识图谱。

如需接入真实 OpenViking，可以保留当前编译与冲突协议，将本地 workspace reader/writer 替换为 OpenViking 的 Content、Compile 和 Snapshot 接口适配器。
