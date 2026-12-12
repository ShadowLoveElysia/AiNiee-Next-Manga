# AiNiee-Next-Manga

本地漫画工程、脚本审校与成品导出工具，独立 Python 包名为 `ainiee-manga`。可以导入一卷原图，保存逐页脚本，登记外部制作的候选图，人工确认后导出整卷。工程可以离线搬迁。

当前版本没有接入自动识字、宿主翻译、图像编辑模型或 WebUI。项目不读取 AiNiee-Next 的 Profile 或密钥，不依赖主仓的 Python 模块、Torch 或 CUDA。旧 `mangaProject` 不会被自动读取或迁移。

## 快速开始

需要 Python 3.12 或更高版本和 uv。在仓库根目录运行，以下为 PowerShell 示例。输入和工程目录可以替换为自己的本地路径。

```powershell
uv sync --locked --no-dev
$manga = ".\.venv\Scripts\ainiee-manga.exe"
$project = "D:\Manga\work\vol01.amproj"
& $manga import "D:\Manga\input\vol01.cbz" $project --source-language Japanese --target-language Chinese
& $manga verify $project
$volume = & $manga status $project | ConvertFrom-Json
$first = $volume.pages[0]
& $manga strips $project $first.page_id --max-height 2048 --overlap 128
```

也可通过 `uv run --locked --no-dev ainiee-manga --help` 查看入口。Linux 和 macOS 安装后的可执行文件在 `.venv/bin/ainiee-manga`。

- 输入支持单张 PNG、JPEG、WebP，递归目录和 ZIP、CBZ。按路径的数字顺序排列。重复图像共享资产，页面 ID 各自独立。整卷导入只产生一个可撤销的修订。
- 输入目录与目标工程应分开。导入、快照、导出均要求目标不存在。ZIP 仅接受未加密的 Stored 和 Deflate，不按压缩包文件名向磁盘解包。拒绝越界路径、链接和重复页路径。
- 单张上限 64 MiB 和 8000 万像素，整卷最多 2000 页、10000 个目录项、40 亿像素。批量导入的总输入与展开大小各限 2 GiB。ZIP 中央目录读取上限 16 MiB。
- 规范化工作图为 EXIF 方向校正后的 RGBA PNG。脚本与切片使用该图的像素坐标。切片优先避开脚本中的文字框，再寻找低纹理行。未提供脚本时无法判断未标记文字的位置。重叠带为上下文，每个文字条目只属于一个切片。文字区域超过窗口上限时会提示增大窗口。

## 单页审校

`status` 显示工程和页面的修订号、原图哈希、脚本指纹与候选状态，默认不打印对白。脚本输入结构见 [PageScript JSON Schema](contracts/page-script.schema.json)。

| 脚本字段 | 取值 |
| --- | --- |
| `page_id`、`source_sha256` | 取自同一页的状态。哈希对应原始文件字节 |
| `rules_digest`、可选的 `context_digest` | 实际使用的规则与上下文的 SHA-256，64 位小写十六进制。无规则时可使用空字节串的 SHA-256 |
| `items` | 每条包含稳定的 `item_id`、独立的正整数 `reading_order`、`approx_bbox`、`source_text` 与 `target_text` |
| `approx_bbox` | `[x1,y1,x2,y2]`，左上角为原点，包含左上边界，不含右下边界。矩形只表示位置 |
| `locked` | 设为 true 后，不允许静默删除该条或修改原译文。确需改词时为该次提交传入 `--unlock ITEM_ID` |

以第一张有字页为例，先准备对应的 UTF-8 脚本文件和与工作图同尺寸的候选图。下列命令逐条执行，每次写入成功后再进行下一步。

```powershell
& $manga set-script $project "D:\Manga\review\page01.json" --revision $first.revision
$bound = (& $manga status $project | ConvertFrom-Json).pages[0]
& $manga candidate $project $bound.page_id "D:\Manga\review\page01.png" --revision $bound.revision --script-revision $bound.script_revision --script-hash $bound.script_hash
$review = (& $manga status $project | ConvertFrom-Json).pages[0]
$review.candidates
```

制作候选图时保留当时的 `script_revision` 和 `script_hash`。回传时 `--revision` 取当前页修订，脚本参数仍用制作时的值。脚本变化会使先前候选过期并清除采纳。迟到的旧结果可以留档，但无法采纳。尺寸校验通过仍需人工核对文字与画面。

```powershell
# 核对后按实际候选选择，此处选列表第一项
& $manga accept $project $review.page_id $review.candidates[0].id --revision $review.revision
```

确认原本没有文字的页面可用 `no-text PROJECT PAGE_ID --revision N`。有脚本的页面必须走候选采纳。页面操作使用**页修订**，`undo PROJECT --revision N` 与 `redo PROJECT --revision N` 使用**工程修订**。为可重试操作传入唯一的 `--edit-id`，重试时保持请求内容和 ID 一致。收到冲突请重新读取状态并保留本地草稿。

## 导出与搬迁

```powershell
& $manga snapshot $project "D:\Manga\backups\vol01.amproj"
& $manga verify "D:\Manga\backups\vol01.amproj"
& $manga export $project "D:\Manga\output\vol01.cbz"
& $manga export $project "D:\Manga\output\vol01-png"
```

- 导出按页序输出 `0001.png` 起的工作图。任一页未确认、资产缺失或哈希不符，整卷导出会失败。可在工程外或工程内的 `exports/` 下输出。
- `state.sqlite` 是当前状态的权威来源。原图与工作图按内容哈希保存在 `blobs/sha256/`。快照使用 SQLite 备份接口，再复制并校验已登记的素材，包含撤销历史仍需要的图像。快照中的 `manifest.json` 与 `pages/` 是该时刻的可读视图，后续编辑不会自动刷新这些视图。请用命令或接口写入更改。
- 工程使用本机 SQLite WAL。搬迁时优先复制已完成的快照，单独保留导出成品。快照保留原工程 ID，不要把原件与同 ID 的快照同时放入同一服务目录。仅打开可信的本地工程。

## 本地服务与接口

将至少 32 个字符的私密随机令牌通过进程环境变量 `AINIEE_MANGA_TOKEN` 注入服务和宿主，避免放进命令参数、URL、工程或浏览器。启动命令如下。

```powershell
& $manga serve --data-dir "D:\Manga\work" --port 8767
```

服务只监听 `127.0.0.1`，拒绝带 Origin 的浏览器请求，使用单用户 Bearer 鉴权。每个目录只运行一个服务。启动时索引目录下的直属 `*.amproj`。服务运行期间通过 CLI 新建或移动工程后，重启服务重新发现。索引可重建，各工程保留自身的修订、回执和事件。

- 通过 `/v1/health` 与 `/v1/capabilities` 检查版本和能力。批量导入、切片规划、快照与整卷导出从本机 CLI 执行。
- HTTP 接口支持分步上传原始字节、添加页面、提交脚本、登记和采纳候选。使用 `client_edit_id` 与 `expected_revision` 提交编辑。单页图像使用资产返回的 `url` 和 `working_url` 获取。
- 用实例或工程的 `bootstrap` 取得快照与 `snapshot_cursor`，再通过对应事件流的 `Last-Event-ID` 续读。收到 `stream.reset` 时重新获取该流快照。
- [OpenAPI](contracts/openapi.json) 和 [SSE 事件](contracts/events.schema.json) 由运行时代码生成。宿主只需共享协议，宿主侧保管模型凭据和规则。

## 开发

```powershell
uv sync --locked
uv run --locked python tools/export_contract.py
uv run --locked ruff check src tools
uv build --wheel
```

本机临时测试与样本位于忽略的 `tmp/test/`，不会打入 wheel。
