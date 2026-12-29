# AiNiee-Next-Manga

独立 Python 包 `ainiee-manga` 管理可搬迁的漫画工程。0.10 同时支持一键直出和传统翻译。两种方式共享原图、台词、审校历史、候选图与 PNG、CBZ 整卷导出。

## 从主程序按需下载

新版漫画工作台支持从主仓发布附件下载独立扩展。启动主程序，选择“漫画翻译 → 下载漫画扩展 → 启用扩展”。主仓工作流从本仓构建通用 wheel，作为 `ainiee-manga.zip` 随主程序版本发布，由主仓更新清单校验。主仓的“设置 → 关于”决定更新通道和 GitHub / CNB 下载源。若本仓为私有仓库，须在主仓配置只读的 `MANGA_REPO_TOKEN`。发布到公开 Release 的 wheel 包含可读的 Python 模块。

受管扩展复用主程序解释器，默认不会发送图片。工程保存在用户主目录的 `.ainiee-next/manga/projects` 下，停用和更新均保留。主程序退出后须再次手动启用。一键直出在 WebUI 内分别设置识别与绘图的 API 地址、模型和密钥。勾选保存后，设置跟随主程序当前 Profile。切换 Profile 后需重新启用扩展。提交时仍需用户确认。

## 从源码联合启动

需要与本版配套的主仓源码、主仓自己的 `.venv` 和已构建的 `Tools/WebUI/dist`。主仓首次使用时按其 WebUI 说明构建前端。以下命令在独立漫画仓执行，按实际路径替换可信的主仓和工作目录。

```powershell
uv sync --locked --no-dev
.\.venv\Scripts\ainiee-manga.exe webui --host-root "D:\AiNiee-Next-main\AiNiee-Next" --data-dir "D:\Manga\work"
```

打开 [漫画翻译](http://127.0.0.1:8000/#/manga)。可用 `--port 8010` 改变 WebUI 端口。每次启动使用独立的回环端口和随机令牌，退出时按 Ctrl+C。已有 WebUI 或桌面壳可使用下文的分开启动方式。

1. 选中工作目录下已有的工程或创建新卷。选择 PNG、JPEG、WebP，按数字顺序一次加入整卷。CBZ、ZIP 和文件夹可在服务启动前用下文的 CLI 导入。
2. 框选原图上的文字，录入原译文，调整顺序或锁定台词。保存修改会使原有候选过期。若多个窗口同时编辑同一页，先复制需要保留的草稿再放弃本地修改。
3. 选择传统翻译可自动处理整卷，或在画布逐页精修。阅读稿和人工定稿分别交付。

### 整卷工作流

工作台通过 `capabilities.unattended` 探测能力。整卷 `run` 可在 `traditional.workflow` 指定 `smart` 或 `auto`，两者均自动合成、核字并生成阅读稿。智能审校会优先定位异常，全自动直接提供下载。省略或设为 `manual` 时沿用工作台台词稿流程。单页、选区和标记不参与整卷交付。

在主程序「设置 → 漫画翻译 → 高级选项」可关闭默认开启的 `traditional.auto_repair`。配置随任务保存，续跑沿用原值。命令行新建传统任务用 `--no-auto-repair` 关闭。自动检查仅用本地检测、已安装的识别组件、原始图层和渲染坐标。核字保留数字、专名及标点含义，接受等价的竖排标点和排版换行。每框最多两轮本地修复。固定字号、手工布局和锁定项不做自动重排。

额外的收费处理均需另行选择。`traditional.shorten` 仅对本次新译且难以排下的对白使用已授权文本接口试译短句，检查数字及可容字号。`traditional.visual_check` 仅在使用整页视觉识别并授权发送图片时允许对疑难译图复核。两项都受阶段预算、回执与中断策略约束，不随固定启动参数复用。

整卷可附带 `queue`，每项含另一个工程的 `project_id` 与 `expected_cursor`，同语言方向最多追加 19 卷。按选择顺序递增卷号并逐卷执行。前序任务中断时暂停尚未运行的卷。需按原授权恢复，结果未知的收费请求不自动重发。

整卷完成后，在工程内 `exports/<job_id>/` 保存 `volume.cbz`、`report.json` 和 `report.html`。鉴权后可通过 `GET /v1/projects/{project_id}/jobs/{job_id}/report` 与同路径下的 `reading.cbz` 获取当前有效版本。下载时重新校验页序、译稿、候选、人工定稿及资源散列。问题译图标为 warning，严重错误或缺图标为 original。双检测无字与保留原图单独记录。不会自动代替用户采纳，严格导出规则不变。
4. 使用一键直出时，按下文配置两个图像服务凭据，联合启动命令再加 `--vision-model 模型名`。在工作台核对卷号、页面范围和阶段调用上限，再明确同意发送内容和产生费用。WebUI 不自动采纳结果，不接受运行路径与密钥。任务进度来自本地持久事件流，断线后从快照游标继续。暂停和终止在安全检查点生效。可在工作台或命令行恢复任务。结果未知时，先核对账单再选择重试或跳过。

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

## 0.6 整卷交付和独立版式

用 `ainiee-manga blend PROJECT PAGE_ID BASE_ID OVERLAY_ID MASK.png --revision N` 合成同一版台词的两张有效候选。黑色保留底图，白色使用覆盖图，灰度控制混合。适合把重绘的特效字合入本地排字页。合成只在本机进行，生成新候选并保留既有采纳记录。

主程序的 `manga run` 与 `manga batch` 负责无人值守运行。独立命令 `ainiee-manga deliver PROJECT JOB_ID OUTPUT_DIR` 可以将完成渲染的整卷任务交付为 CBZ、JSON 和 HTML。交付优先保留当前人工定稿，问题译图保留并标记原文件名，没有可用译图时使用原图。不会改变人工采纳记录。普通 `export` 仍只接受已采纳页与确认无字页。

`ScriptItem.layout` 可分别覆盖排字区域、方向、字号上限与间距。旧工程首次使用独立排版前请先备份。旧版扩展不能回写含新版式的工程。

`ainiee-manga layout PROJECT PAGE_ID --item ITEM_ID` 仅返回指定台词的几何、字符数与样式。可多次指定 `--item`。用 `--proposal FILE` 预览符合 [建议契约](contracts/layout-proposal.schema.json) 的改动，增加 `--apply` 后提交一次可撤销的修改。拒绝旧修订、已采纳页、锁定条目、坐标扩张和未授权条目。独立 Agent 接入时由宿主提供允许修改的范围。

支持精细排版的扩展可在“排版与字号”中开启“仅调排版”。拖动虚线框只改变译文位置和范围，原文字框和清字底图不变。“恢复自动排版”清除该框的手动排版设置，保留台词和人工换行。已有字号继续作为上限。固定字号放不下时，调整排字区、方向或换行后再保存。旧扩展不显示这些选项，含固定字号的新稿请使用兼容的扩展打开。

传统排版参考 [Koharu 0.123.1](https://github.com/koharu-rs/koharu/tree/5bf92bb705caf2ee2e0c51e7f52d6b13d3bfff6d) 的整段断行、竖排混排和气泡分行思路，使用本地字体测量和现有分割蒙版独立实现。竖排从右向左齐头，短数字和成对问叹号可合占一格。缺少可靠气泡轮廓时退回矩形，保留人工检查和调整入口。

自动对白在有 HighRes 文字遮罩时参考[原稿的行列宽度与笔画](https://github.com/koharu-rs/koharu/blob/86574ac27c7ad84a992e7ce9e90e49d4f4b6ba4f/crates/koharu-ml/src/koharu_layout_highres/measure.rs#L215-L316)。排版会降低细小注音对字号的影响，粗笔画对白优先试用同系列粗体。缺少粗体或字符覆盖不完整时继续按原顺序选字体。指定 `AINIEE_MANGA_FONT` 后优先使用指定字体。自动匹配无法精确还原原作字体。

中文嵌字默认不另加字距，横排行距与竖排列距以字号的 120% 为基准。原稿双列间距和手动间距仍可调整。竖排微软雅黑的汉字在原字格内留出少量空白，逗号优先使用本机带弯尾的字形。参考 [fushi-layout 的标点分类](https://github.com/hajisensai/fushi-layout/blob/3bf1274810a5be22a28701941049ac98159ba0fa/crates/fl_engine/src/text/cjk_spacing.rs)和[竖排行末处理](https://github.com/hajisensai/fushi-layout/blob/3bf1274810a5be22a28701941049ac98159ba0fa/crates/fl_engine/src/layout/vertical_line.rs)，本地排版分别计算行内和行末的标点占位，优先避免在停顿前后拆出单字。短句自动排版在气泡安全范围内按可见字形整体居中。

中文对白默认按原稿笔画、文字用途和已有语气选字。用 `--font-preset rounded` 统一圆体时，较大的粗笔画对白和喊声优先用 Bold，小字优先用 Medium。另可选 `sans`、`serif`、`handwriting`（霞鹜文楷）、`xiaolai`（小赖字体）或 `pop`。

0.11.0 起，`auto` 参考同页相近字号的气泡对白区分普通字重和强调。泡外有手写特征的批注优先使用[小赖字体](https://github.com/lxgw/kose-font/releases/tag/v3.126)，由 LXGW 基于 Nozomi Seto 的濑户字体改造。缺字时依次尝试文楷、黑体及系统字体。气泡检测缺失时保留原框，不依靠框的位置猜测笔迹。泡外对白按清字底图的局部对比度、字号和可用留白调整反色描边，最多 3 px。

竖排短句遇到两个可用列时，在不拆开受保护词组的前提下优先平衡列长。中文竖排对白在默认和精简模式下会把紧跟中文的半角句点、冒号和分号按中文标点显示，保留数字与网址中的分隔符。人工换行、固定字号和锁定框沿用已有规则。

自动和智能工作流开启本地自动修复时，个别区域背景复杂或放不下译文会保留原框像素，其他框可继续嵌字。局部候选只供复核，报告使用 `partial_lettering` 标明对应的框和失败原因。每页最多隔离八个框。所有框均失败、指定排版、手工锁定或全页安全检查不通过时仍需人工处理。

日文 Hayai 识别开启自动修复后，程序会用本地识别头在两种缩放下复核紧凑数字和单位。已有译稿只提示可疑数字和单位，不自动改写。高分辨率检测还会复核白底气泡右上角的孤立假名，并标出可能包含对白的成组手写拟声词区域。只有已确认可归属的文字才会进入清字掩膜。

默认 `--punctuation breaks` 仅在换行或换列时隐藏逗号。选择 `original` 保留标点，选择 `compact` 时，中文漫画翻译会提示模型用全角逗号标出自然停顿。自动竖排以词组、数量单位和停顿为先，参考原稿的列长。换列处不印逗号，列内停顿留小空隙，末尾的逗号和中文句号也会隐藏。数字之间的逗号、问叹号和省略号保留。自动竖排参考 [fushi-layout 的换行测量](https://github.com/hajisensai/fushi-layout/blob/3bf1274810a5be22a28701941049ac98159ba0fa/crates/fl_engine/src/layout/breaking.rs)和[竖排标点定位](https://github.com/hajisensai/fushi-layout/blob/3bf1274810a5be22a28701941049ac98159ba0fa/crates/fl_engine/src/layout/vertical_flow.rs)，按可见字形收紧列首开括号、列末闭括号的留白。测量、预览和合成共用断点和显示范围，原译稿中的标点保持不变。

随附 [5 个开源字体家族及其许可](src/ainiee_manga/fonts/NOTICE.md)，无需系统安装。全局 `AINIEE_MANGA_FONT` 或各用途的 `AINIEE_MANGA_FONT_DIALOGUE`、`AINIEE_MANGA_FONT_EMPHASIS`、`AINIEE_MANGA_FONT_HANDWRITING`、`AINIEE_MANGA_FONT_XIAOLAI`、`AINIEE_MANGA_FONT_THOUGHT`、`AINIEE_MANGA_FONT_NARRATION`、`AINIEE_MANGA_FONT_EFFECT` 可指定本机字体。手写、语气与标题判断仍需抽查。

本地 Hayai 自动修复会检查横排列表、分离注音、按分格补检未覆盖的日文批注。小字需多次识别一致。署名和背景过于复杂的图案字可保留原图。清字时保护跨越裁片的画线，并按网点周期寻找可复用的背景。

自动中文对白参考 [Koharu 的中文词边界](https://github.com/koharu-rs/koharu/blob/5bf92bb705caf2ee2e0c51e7f52d6b13d3bfff6d/crates/koharu-renderer/src/text/breaks.rs)，320 字以内优先使用系统 ICU 词典。无需联网或另装分词模型。没有 ICU 时仍保护说话人、日文原稿与译稿共用的汉字词、叠词和常用数量词。系统词典版本、未登记的译名和过窄的气泡都可能影响断句。人工换行、锁定、指定字号和手动排字区优先，排版不会在气泡间调换文字。

竖排参考 [Koharu 的整段断行](https://github.com/koharu-rs/koharu/blob/5bf92bb705caf2ee2e0c51e7f52d6b13d3bfff6d/crates/koharu-renderer/src/text/lines.rs)和[轮廓内试排](https://github.com/koharu-rs/koharu/blob/5bf92bb705caf2ee2e0c51e7f52d6b13d3bfff6d/crates/koharu-renderer/src/text/fit.rs)，先找共用的列首，再比较各列可用高度、边缘留白和整块偏移。短句可以一列读完，长句优先沿用原稿的多列节奏。结合 [MTU 的单字行与标点评分](https://github.com/hgmzhn/manga-translator-ui/blob/6f285bbd9a8d4ea80d046240a36f1fa420f4a808/manga_translator/rendering/auto_linebreak.py#L85-L122)及[中文后缀处理](https://github.com/hgmzhn/manga-translator-ui/blob/6f285bbd9a8d4ea80d046240a36f1fa420f4a808/manga_translator/rendering/chinese_linebreak.py#L547-L585)，中日文短对白最多再试三个相近字号，尽量让句尾助词跟随正文。多行项目符号列表优先左对齐。

**HighRes** 是来自 [Koharu](https://github.com/koharu-rs/koharu) 的高分辨率漫画版面检测模型。使用支持 HighRes 的扩展时，可在漫画工作台的模型列表中单独安装 [HighRes](https://huggingface.co/erdeneetemp/koharu-layout-highres-onnx)（ONNX，约 175 MB，Apache-2.0），再选本地 Hayai。常用模型包保持不变。命令行和 API 仍使用标识 `koharu_layout_highres`。未安装或启动前设置 `AINIEE_MANGA_HIGHRES=0` 时，Hayai 沿用 RapidOCR 和可选 CTD 的检测方式。已安装的权重校验失败时请重新校验模型。CPU 运行高分辨率模型较慢，推荐有足够显存时使用。

普通对白按分格、气泡、文字块处理，拟声词只列为检测结果。工程首页、末页和有较大气泡外文字块的页面会用本地 RapidOCR 复核横向行框。连续至少三行且间距稳定时，Hayai 逐行识别，结果保留换行并归入同一文字块。此处借鉴 [MTU 的分行检测](https://github.com/hgmzhn/manga-translator-ui/blob/6f285bbd9a8d4ea80d046240a36f1fa420f4a808/manga_translator/detection/default.py)，采用现有识别组件。不会因此启用云端识图。属性列表优先横排，组合数值、加成和等级标记尽量保持完整。手动方向、字号和排字区优先。

清字和排版共用检测结果。清字优先填纯色或延续网点，复杂背景按遮罩连通块取原图上下文，局部插值或使用已安装的 LaMa，仅回贴遮罩内像素。至少三处自动对白有安全区时，参考实测可容字号中位数协调接近的字号。已有候选的清字底图仍按原有条件复用。

连体气泡的自动对白排版改编自 [KeeE-dor / manga-remake-ui 的气泡分区算法](https://github.com/KeeE-dor/manga-remake-ui/blob/010d393bcb66e65f26c13fddfd805f0c8dc5ad2b/scripts/layout/mask.py#L186-L248)（[MIT 许可](LICENSE.manga-remake-ui)）。排版时按文字框中心到泡壁的距离收缩轮廓，再把原轮廓内的像素分给最近的核心区。每个核心区须对应一个完整的原文字框，并通过清字底图的安全检查。遇到手动排版、锁定、归属不明或安全区不足时，仍沿原文字框之间的空隙切分。分区只影响排字位置，不扩大清字范围。

异形气泡的自动中文对白参考 [Amster-Ilvil / Folirina 的逐行安全范围](https://github.com/Amster-Ilvil/Folirina/blob/2684955bf46d2adde3a7d7a1ac0f6c937146c26e/src/manga_hd_transfer/ocr_review_lettering.py#L574-L622)和[竖排试位](https://github.com/Amster-Ilvil/Folirina/blob/2684955bf46d2adde3a7d7a1ac0f6c937146c26e/src/manga_hd_transfer/ocr_review_lettering.py#L917-L951)（[MIT 许可](LICENSE.Folirina)）。横排和缺少原稿测量的竖排在居中放不下时，先沿各行列穿过中心的连续安全区试排，再考虑缩小字号。竖排仍从右向左齐头，人工换行和安全边界保持有效。

HighRes 会检查宽文字块左侧紧邻的圆点。连续 3 至 12 个小点与正文对齐、间距稳定，且补入区域没有越过所属分格或碰到其他文字、拟声词时，清字遮罩会补上这些点。复核行数与点数一致时，识别裁片也包含这些点。升级后重新识别会使用新的检测结果，原有台词和已保存的底图不会自动重写。

清字采用以下局部判据，预览和正式合成共用同一实现。

- 偏移至少为 10 且本机有 OpenCV 时，在接近纯白或纯黑的不透明纸面上，参考 [BallonsTranslator 的连通块筛选](https://github.com/dmMaze/BallonsTranslator/blob/fb4a3a410eb03b148a6074ee1c9d47e61825550c/ballontranslator/modules/textdetector/ctd/textmask.py#L105-L146)，根据笔画与已有遮罩的重合度补齐相连的浅色字边，保护从外部伸入的画线。网点延续不使用这一步。
- 参考 [Koharu 的背景取样](https://github.com/koharu-rs/koharu/blob/86574ac27c7ad84a992e7ce9e90e49d4f4b6ba4f/crates/koharu-pipeline/src/stages/inpaint/flat.rs#L219-L323)，局部取色与插值排除同一文字框内其余待修像素。在复杂背景上，HighRes 遮罩里单独成块、横纵方向均呈周期性的小片网点会保留原图。网点与字形相连时仍需检查修复效果。
- 参考 [manga-translator-ui 的同框合并](https://github.com/hgmzhn/manga-translator-ui/blob/6f285bbd9a8d4ea80d046240a36f1fa420f4a808/manga_translator/inpainting/ballon_fill.py#L421-L524)，同框紧凑的文字共用一次修复。以实际遮罩面积判断疏密，给 512 像素的 LaMa 输入保留上下文。分散或过大的区域继续逐块处理，空隙保留原图。

- 采用网点延续时，若 HighRes 遮罩外围的亮度和高亮像素比例都明显高于两侧网点，默认偏移及以上会逐圈补清白描边，最多三圈。检测不到亮边就停止。已有候选复用旧底图时不会重新清字。

### 本地分步预览

查看 `GET /v1/capabilities` 的 `stages`。以下均为工程下的 `POST /v1/projects/{project_id}/pages/{page_id}/...`，要求原有 Bearer 鉴权。请求使用最新工程快照的 `expected_cursor` 和页面的 `expected_revision`。冲突返回 409。操作不修改台词、候选或修订号，也不调用图像服务。

| 路径尾段 | 额外参数 | 返回 |
| --- | --- | --- |
| `detect` | 无 | 检测器、区域类型、工作图坐标、文字方向、阅读顺序和可用的复核行框。补充行框没有 HighRes 置信度 |
| `mask` | `bounds`、可选 `mask_dilation_offset` | 局部二值遮罩 `mask_png` 和修补方式 |
| `inpaint` | 同上 | 同一遮罩、局部底图 `image_png` 和各块实际方法 `methods` |

图片字段是 Base64 PNG。坐标为左、上、右、下，右下不含。矩形最小 9 × 9，最多 800 万像素，避开锁定、保留原文和标记区域。偏移为 0 到 100 的整数，默认 10。HighRes 遮罩采用 [MTU 的简化扩张思路](https://github.com/hgmzhn/manga-translator-ui/blob/6f285bbd9a8d4ea80d046240a36f1fa420f4a808/manga_translator/mask_refinement/text_mask_utils.py#L476-L524)，偏移 10 对应一次 3 × 3 椭圆膨胀，再做一次基础 3 × 3 膨胀。偏移 0 只保留基础膨胀。自定义偏移只作用于本次预览。

排版设计调研参考了 [Koharu](https://github.com/koharu-rs/koharu) 的文字、气泡与修补分层，[Manga Translator UI](https://github.com/hgmzhn/manga-translator-ui/blob/main/doc/SETTINGS.md) 的排版参数分组，[BallonsTranslator](https://github.com/dmMaze/BallonsTranslator/blob/dev/README_EN.md) 的气泡区域排版与样式编辑，以及 [Saber Translator](https://github.com/MashiroSaber03/Saber-Translator) 的单气泡调整与批量样式应用。以上为交互和流程参考。

- [Comic Text Detector](https://github.com/dmMaze/comic-text-detector) 与 [CTD ONNX 权重](https://huggingface.co/mayocream/comic-text-detector-onnx) 用于补充本地文字定位和约束修补蒙版。
- [Speech Bubble YOLOv8m-seg](https://huggingface.co/kitsumed/yolov8m_seg-speech-bubble) 提供气泡轮廓。排版前会向内收缩并检查底图，防止文字贴边。
- [Hayai OCR](https://pypi.org/project/hayai-ocr/) 与 [Supernova INT8](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx) 用于裁图识别。
- [LaMa](https://github.com/advimman/lama) 与 [ONNX 转换版](https://huggingface.co/Carve/LaMa-ONNX) 用于难以延续的复杂背景。纯色和可连续复制的网点优先使用本地填充。
- [ONNX Runtime CUDA](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) 是可选加速后端。

宿主只发布组件清单。权重及其上游代码各有许可，清单中的标签来自具体模型仓库。自行再分发前需核查权重、代码和运行库的许可与署名要求。

## 0.16 高清档疑难框预检

仅在配套宿主管理的 `highres` 预设下提供，默认关闭。语言工作台和传统面板可为本次任务选择本地 8B 或独立 OCR API 预设，指定目标裁片、裁片加所属分格或裁片加整页。没有可靠分格时只计入目标裁片。已保存手稿、空读、拟声保护项和未选中条目不作为预检样本。每页可设 0–3 框，每卷设独立上限，受任务总预算限制。需要在线翻译时，每个尚未完成的页面保留一次翻译额度。复检计划不会被固定表单或工程偏好自动沿用。

当前只做条件核验。预检不上传漫画图、不向 8B 提交作品、不生成或替换读法。云端仅检查预设和服务身份。本地按需核验 Q4_K_M 与 F16 视觉投影、运行时、随机回环端口归属、临时鉴权、上下文和双图模板。无可用候选或额度时不加载模型。失败保留本地读法和人工复核。原有空裁片补录、视觉校对和文本翻译仍分别遵循原开关。

主仓 CLI 在 `manga run` 或 `manga resume` 时可显式附加 `--preset highres --ocr-recheck local --recheck-model Qwen3-VL-8B-Instruct-Q4_K_M --recheck-scope crop --recheck-per-page 1 --recheck-max-calls 3 --allow-ocr-recheck`，新任务须另设 `--max-calls`。仅对本地 OCR 的 `ocr` 或 `run` 阶段开放。云端预设使用 `--ocr-recheck cloud --recheck-api PRESET_ID --recheck-model MODEL` 并单独确认范围、额度和云端图片许可。这些许可也可能启用用户另选的常规在线步骤。恢复时须再次提供原计划和确认，不能通过切换预设或修改上限扩大复检范围。

客户端先检查 `capabilities.ocr_recheck.preflight_only`。请求字段为可选的 `ocr_recheck` 与一次性 `allow_recheck`，云端预设的 `recheck_service` 摘要仅由宿主填入。旧服务不发任何新增字段。每页 `ocr_preflight` 区分符合条件的数量、预算内数量和状态。计划数量不作为实际调用，实际请求与重试仍以 Journal 记录为准。未迁移工程数据库。含此计划的任务请使用 0.16.0 以上版本恢复。

## 0.15 本地 OCR 复核

传统任务或「仅识别原文」完成后，打开「校对台词」中的「核对识别结果」。未识别的页可直接选择「本地识别并保存，逐框核对」。按页列出需要人工判断的框，最多优先标出三处。可以比较主读、交叉读法和重裁结果，也可以补字或保留原画。橙色轮廓表示原图中的差异位置，定位有歧义时标出整行。启用本地交叉识别后，手动框选也可以比较读法。手动框选和普通预览不写任务回执。

确认原文只保存本地决定。已有译稿改字后需要重新翻译和排版。只有原文的页面可用「复用原稿翻译」，已明确保留的区域继续跳过，拟声词保持单独授权。未生成译稿时，先前核对过的原文受保护，请在覆盖识别前先处理或撤销这些决定。复核本身不调用翻译或外部模型。旧任务缺少绑定信息时继续使用原有编辑器。

客户端先检查 `stages.ocr_review.status` 为 `ready`。通过工程下的 `GET pages/{page_id}/ocr-review` 读取当前页复核项。向同一路径 `POST` 提交 `expected_revision`（页修订）、唯一的 `client_edit_id`、`item_id`、`binding` 与操作。采用读法传 `action=use` 和 `choice_id`，手动改字传 `action=edit` 和 `text`，保留原画只传 `action=keep`。断线重试使用相同请求和编辑 ID。撤销、重做使用现有工程历史和工程修订。选区识别可按能力传 `review=true`，旧客户端默认响应保持不变。

独立命令 `ocr-review PROJECT PAGE_ID DESTINATION.json` 可把当前页的读法保存到工程外的新文件。该文件含原文，请妥善保管。`ocr-resolve PROJECT PAGE_ID DECISION.json` 接收与上述 POST 相同的单项决定，标准输出仅含编辑回执。原始 OCR 任务的导出始终是当时的识别结果。新决定保存在工程历史中，不改 v1 脚本格式。旧版本不理解这些决定，尤其是未生成脚本的原文和空读区域，继续编辑这类工程请使用 0.15.0 或更高版本。

## 0.8 画布编辑与任务控制

- 传统翻译工作台在原图、译图和侧栏共用同一条草稿。拖动或缩放会同步识别框和排字框，坐标为工作图像素。双击原图改原文，双击译图改译文。Enter 结束，Shift+Enter 换行，Esc 撤销本次输入。只在“保存并合成”时登记新候选。
- 根据 `region_editing` 开启选区工具。工程下的 `POST pages/{page_id}/region-ocr` 只在本机用 Hayai 或 RapidOCR 识别裁片，四边坐标按左、上、右、下排列，右下不含。最小 9 × 9 像素，最多 800 万像素。请避开锁定框和边缘标记。
- 可只回填原文。确认翻译时通过 `POST jobs` 提交 `action=region`、`region_id`、单条 `reviewed`、`page_id`、`expected_cursor` 和原范围授权，`max_calls=1`。不提交图片和其他气泡。完成后从任务详情读取 `region_text`，工作台核对页修订和原条目后再合并到当前草稿。
- 根据 `job_control` 显示暂停、终止，使用 `POST jobs/{job_id}:pause`、`POST jobs/{job_id}:terminate` 和 `POST jobs:resume`。命令行对应 `pause PROJECT JOB_ID`、`terminate PROJECT JOB_ID` 和 `resume PROJECT JOB_ID`。恢复沿用原任务、授权范围与预算。已有回执可直接复用，只有新调用才占用额度。
- 终止不可恢复。保留已完成页面、候选和回执。请求发出后仍可能计费。若终止时结果未知，核账后选择跳过以关闭未决回执，不会重发或处理下一页。请在切换版本前结束运行中的任务，含新任务状态的工程请用 0.8 或更高版本读取。

## 传统翻译（Mode B）

工作台使用主程序现有的 RapidOCR、NumPy、OpenCV 和 Pillow。独立环境可用 Pillow 给现有译稿排字，自动识字还需安装 rapidocr-onnxruntime 1.4.4 及其依赖。字体默认从系统常用字体中选择，命令行可通过 AINIEE_MANGA_FONT 指定首选字体。

```powershell
& $manga run $project --engine traditional
& $manga run $project --engine traditional --until recognize --local-only
& $manga run $project --engine traditional --page-id $first.page_id --redraw --direction vertical --local-only
```

第一条预览，第二条仅本地识字，可用 transcript 读取记录。第三条给已有有效译稿本地排字。方向可选 auto、horizontal、vertical。保留原图、清字底图和待审候选，检查背景与文字后再采纳。

- 默认 --ocr rapidocr，主要适合中英文。--ocr hayai 使用本机检测器定位后裁图给 Hayai v2.7 ONNX，受管工作台可按需安装。未翻译的页面通过 --host-root、--max-calls 和 --allow-cloud 授权主程序翻译文本与上下文。离线模式不允许调用翻译服务。
- --ocr cloud_ocr 逐框上传裁图，期望纯文本。--ocr vision 上传整页工作图，期望 VisionPage JSON。两者需额外提供 --allow-images、--vision-model 和下文的识别服务环境变量。图片和文字交给不同服务，均可能计费，重复请求也可能计费。续跑需再次授权且识别端点和模型必须一致。传统模式不调用绘图接口。
- 可在 WebUI 对未翻译的单页先本地识别，再校对文字、位置和顺序。所有译文留空即可提交校对后的原文给主程序翻译，全部译文手动填好并保存后则可完全本地排字。
- 含传统任务或新候选底图的工程请使用 0.5.0 或更高版本继续编辑。

## Mode A 单卷流程

先预览。此命令只读工程，不加载宿主配置，不联网，也不创建任务。统计按页面计算，实际调用数受缓存、切片、重试和识别结果影响。

```powershell
& $manga run $project
& $manga run $project --page-id $first.page_id --until translate
```

### 一键直出与保密要求

**一键直出不适用于保密环境。** 根据服务条款和账户设置，模型提供商可能保留提交的图片与文字，用于训练下一代模型。部分生成式模型会在图片中嵌入肉眼不可见的隐形水印。涉及隐私、保密或未公开稿件时，请使用本地审校，手动录入译文并导入同尺寸译图。

一键直出自动识别、翻译、嵌字，适合快速生成阅读稿。不同工程可以并发，同一卷按页顺序处理以保留上下文。译文质量受模型和原图影响，请复核人名、语气和漏字。逐页出图成本较高，重试或未通过质检也可能计费。建议先试译一页。

生成图与原画布尺寸不同时，扩展保留原始返回图，将候选图等比缩放至原画布并在需要时居中补白。长图切片先适配再拼接。适配后的图仍须接受画面和文字检查，请留意线条、网点和气泡位置。手动上传、蒙版和导出仍要求匹配原画布。

### 使用云端前

独立运行时，在启动进程前设置完整的 OpenAI 兼容接口地址。识别与绘图可使用不同服务。外部服务使用 HTTPS，本机回环地址可使用 HTTP。服务地址不得包含凭据、查询参数或片段。更改接口或绘图模型后，请重启扩展使配置生效。

只处理已获准发送给对应服务的页面。启动和恢复必须显式传入 `--allow-cloud`。通过进程环境注入服务凭据，避免放进命令、工程和日志。

| 阶段 | 数据与配置 |
| --- | --- |
| 识字与成片核字 | 使用 `AINIEE_MANGA_VISION_URL`（以 `/chat/completions` 结尾）、`AINIEE_MANGA_VISION_KEY` 和 `--vision-model`，将工作图或候选图发给外部图像识别服务。需要支持图像输入和 JSON 输出的视觉模型 |
| 宿主翻译 | `--host-root` 指向可信的 AiNiee-Next 源码目录，使用该目录自己的 `.venv` 与当前翻译 Profile。宿主将文本与规则上下文发给该 Profile 选择的平台。图像凭据不传给宿主，宿主密钥不返回漫画进程 |
| 图像编辑 | 使用 `AINIEE_MANGA_EDIT_URL`（以 `/images/edits` 结尾）、`AINIEE_MANGA_EDIT_MODEL` 和 `AINIEE_MANGA_EDIT_KEY`，将原始工作图或选定切片及替换清单发给外部图像编辑服务。优先解析 base64，只允许不带凭据的同源 HTTPS 结果下载 |
| 本地审校 | 先检查尺寸、文字框外漂移及可见变化。像素检查通过后再独立识字，按几何位置和文字逐项核对。看不清、无字待确认、位置含糊、译文不符或旧结果都不能自动放行 |

以下示例会发起可能收费的请求。`$visionModel` 取自本机环境中的模型名，按实际安装位置设置 `$hostRoot`。

```powershell
$visionModel = $env:AINIEE_MANGA_VISION_MODEL
$hostRoot = "D:\AiNiee-Next-main\AiNiee-Next"
& $manga run $project --allow-cloud --page-id $first.page_id --vision-model $visionModel --host-root $hostRoot --volume-index 1 --max-calls 6 --retries 1
& $manga jobs $project
```

- 去掉 `--page-id` 后按卷内顺序处理所有页面。默认保留现有脚本，跳过已采纳和人工确认无字的页。没有脚本时先识字，再由宿主提交翻译。前 3 页可用的已定稿内容参与上下文和翻译记忆。分卷术语、角色召回和分块沿用宿主逻辑。宿主按页隔离，限流桶不跨页共享，不发起 RAG 或额外的一致性请求。
- `--until recognize` 仅识字，不需要宿主或图像编辑密钥。`--until translate` 停在脚本。识字条目与顺序独立，无法对齐的锁词交给用户复核。用 `transcript PROJECT PAGE_ID JOB_ID OUTPUT.json` 导出识字原文，请把文件放在工程外的私密位置。
- `--replan` 重新识字和评估翻译。人工锁定的原文和译文受保护。前页原译文或摘要有变化时，受影响的脚本会在 `status` 中标为 `context_stale`，阻止误采纳和导出。`--redraw` 以当前脚本重新生成候选，绕过已缓存的图像回执。
- `--strip-height 2048` 将过高页面按文字框和低纹理位置切片渲染。只处理包含目标文字的切片，按各自负责的行拼回。当前初次识字和成片核字仍使用整页。
- `--page-id PAGE_ID --mask PATH` 使用人工确认的同尺寸灰度 PNG 在本地合成。0 表示完全保护，255 表示使用候选像素。其间按灰度混合。文字框只用于定位和质检，不会自动充当安全蒙版。未提供蒙版时，框外漂移检测不能保证像素完全不变。
- 默认即使质检通过也进入人工审校。只有指定 `--accept-passed` 才会采纳像素和复读两项均通过的候选。自动检测阈值尚未用真实漫画标定，建议先抽查。`audit PROJECT PAGE_ID CANDIDATE_ID` 离线检查已有候选，不发送图片，也不采纳。缺少独立核字时报告 `ocr_unavailable`。
- `--max-calls` 是本任务阶段调用次数上限。一次视觉识字、一次宿主逐页翻译、一次图片编辑或一次成片复读各计一次，重试也占用额度。宿主内部可能分成多个文本请求，不能把此上限当作实际 API 次数或金额限制。`--retries` 为 0–3，默认 1，分别限制明确限流、响应格式错误和成片质检失败的重试。`--timeout` 默认 180 秒。

### 查询、取消与恢复

```powershell
& $manga jobs $project
& $manga jobs $project $jobId
& $manga cancel $project $jobId
```

在另一个终端查看进度或取消。每个工程同时只运行一条流水线。任务详情保留尝试号、阶段、指纹和质检报告。取消在阶段边界生效，不能撤回已送达的请求。恢复沿用原任务选项和已用额度，宿主路径需再次指定。实际运行前确认工程与宿主可信。

```powershell
& $manga resume $project $jobId --allow-cloud --host-root $hostRoot --max-calls 12
```

只有需要提高总上限时才传入更大的 `--max-calls`。如果请求超时、服务器返回不确定结果，或者进程在提交后中断，先到服务商核对记录。未核对前普通恢复不会重发。

- 放弃该次请求可运行 `skip-unknown PROJECT JOB_ID`。对应页留待人工复核，不触发网络。其他页可继续恢复。
- 确认愿意承担再次计费的风险后，可在 `resume` 中加 `--retry-unknown`。这可能重复收费。
- 已完成的阶段按指纹复用。不同任务独立计数。暂停后的任务请使用原 ID 续跑。工程和快照包含原文、译文、图像及任务回执，按私密文件保管。

[识别响应](contracts/observations.schema.json)、[带条目 ID 的原文](contracts/transcript.schema.json)与[质检报告](contracts/qa-report.schema.json)均有独立契约。0.4 延续 0.3 的工程格式，可读取 0.2 工程，首次运行会在工程库中建任务表。建议先备份，使用新功能后不要用旧版回写。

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

## 语言处理与版本兼容

0.10.0 的工作台和主程序终端可独立指定识别、翻译、文本审校及视觉复核预设。LanguagePlan 仅保存选择、卷号、估算参数与工作模式，凭据只在执行时解析。原稿、任务回执、提取候选与对比稿均保存在工程中。已有台词和有效识别记录可用于重译、审校和术语提取，复用原稿模式缺稿时不自动上传图像。已保存人工稿优先。视觉双语返回独立验证的原文和译文，使用同一套锁定、历史、排版和分层保存逻辑。

按卷术语、角色召回、翻译记忆、检索和工具调用一致性增强由主程序翻译桥提供。通过系列名称显式关联相同规则档案和语种的前卷，只选择已采纳的历史参考。新增语言字段按需写入，旧工程可读，带有新任务和新字段的工程请继续使用 0.10.0 或更高版本。切换版本前保留工程快照。

## 分层交付

0.9 起，传统任务及手动合成将每框透明图块作为工程资产保存，候选的 `ink` 引用图块及其坐标、字号、方向、字体、颜色和换行位置。合成图、清字底图和逐框图层均随快照搬迁。升级前的工程可以读取，旧候选需在传统模式重新保存并合成后才能导出分层素材。含新图层的工程请使用 0.9 或更新的扩展继续编辑。

主程序新版工作台读取 `saved_layers` 能力，通过经过鉴权的工作图接口获取图块，在本机按页打包 PSD、JSX 与 PNG。扩展自身的命令行导出仍为 PNG 目录或 CBZ。普通交付不会自动启动 Photoshop 或运行 JSX。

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

分开启动时给 WebUI 宿主和漫画服务注入相同的 `AINIEE_MANGA_TOKEN`。宿主通过 `AINIEE_MANGA_PORT` 选择 worker 端口，默认 8767。`serve` 如需启用网页提交，要同时设置 `--web-host-root` 和 `--vision-model` 并配置两个服务凭据。

服务只监听 `127.0.0.1`，拒绝带 Origin 的浏览器请求，使用单用户 Bearer 鉴权。每个目录只运行一个服务。启动时索引目录下的直属 `*.amproj`。服务运行期间通过 CLI 新建或移动工程后，重启服务重新发现。索引可重建，各工程保留自身的修订、回执和事件。

- 工作台可根据 `can_edit_languages` 判断是否支持修改翻译方向。通过 `PATCH /v1/projects/{project_id}/languages` 一起提交 `source_language`、`target_language`、`expected_revision` 和 `client_edit_id`。修改仅影响本工程，运行中不可改。旧译稿和锁定台词保留，候选图及已采纳图过期，下一次翻译将重新处理标为 `language_stale` 的页面。可在历史记录中撤销这次修改。
- 通过 `/v1/health` 与 `/v1/capabilities` 检查版本和能力。工作台通过 `pages:batch` 批量加入已上传资产，使用 `export.cbz` 下载整卷。切片规划、快照与 PNG 目录导出继续从本机 CLI 执行。
- 工程 bootstrap 的 `tasks` 提供最多 50 条任务摘要，优先保留运行中、结果未知和暂停的任务。通过 `job.changed` 跟踪进度，使用 `GET /v1/projects/{project_id}/jobs/{job_id}` 查询详情，使用 `POST /v1/projects/{project_id}/jobs/{job_id}:cancel` 请求取消。`POST /v1/projects/{project_id}/jobs` 默认禁用。启用后仍需携带当前快照游标和明确授权，任务参数不允许指定宿主执行路径。
- HTTP 接口支持分步上传原始字节、添加页面、提交脚本、登记和采纳候选。使用 `client_edit_id` 与 `expected_revision` 提交编辑。单页图像使用资产返回的 `url` 和 `working_url` 获取。
- 用实例或工程的 `bootstrap` 取得快照与 `snapshot_cursor`，再通过对应事件流的 `Last-Event-ID` 续读。收到 `stream.reset` 时重新获取该流快照。
- [OpenAPI](contracts/openapi.json) 和 [SSE 事件](contracts/events.schema.json) 由运行时代码生成。宿主只需共享协议，宿主侧保管模型凭据和规则。

## 开发

下列命令会在本机生成本文引用的 `contracts/` 契约文件。该目录不随源码和 wheel 分发。

```powershell
uv sync --locked
uv run --locked python tools/export_contract.py
uv run --locked ruff check src tools
uv build --wheel
```

本机临时测试与样本位于忽略的 `tmp/test/`，不会打入 wheel。
