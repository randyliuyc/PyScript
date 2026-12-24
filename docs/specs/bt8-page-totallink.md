# BT8 页面：参数传入与方案确认回传

- BT8 页面与方案确认流程已实现。暂缓事项见第 13 节。
- 本规格涵盖 BT8 页面、计算服务、环境配置及其与 TotalLINK 模型的接口和落库契约。
- 701 恢复契约见 `docs/adr/0005-bt8-history-restore-from-701.md`；锁定持久化见 `docs/adr/0006-lock-state-snapshot-in-mfgmatbts.md`
- 2026-12-03 增强：5.4 上次确认方案恢复、5.5 落位回填、5.6 方案锁定与增量结果、6 显示调整、5.2 并行搜索。需求 10（实际色比回写目标）与需求 11（精梳 J）暂缓，见第 13 节
- 2026-12-09 增强：5.5 新增「清除位置」行内链接，一键清空所有 `POSITION`（issue #12）
- 2026-12-09 增强：5.4/5.6 锁定状态随确认快照写入 `MFGMATBTS.LOCKFLG`，打开页面时与已确认方案一起恢复（ADR-0006）；TotalLINK 701/801 同步改动

---

## 1. 背景

TotalLINK 的模型行里放一个链接按钮，点开本机 `page_server` 上的 BT8 页面。页面接收该行带来的登录凭据与三个业务参数（`MFGNUM/MFBLIN/YARNGRP`），自行查模型 700 取输入、算完由操作员选定一个方案，确认后把**全部方案**以 JSON 回传给 TotalLINK，由服务端模型解析落库。

本地服务默认使用 8765 端口。BT8 页面提供计算、环形排布交互和确认回传。

---

## 2. 地址与路由

功能不再挂在根路径，每个功能有自己的页面地址：

| 方法 | 路径 | 行为 |
|---|---|---|
| GET | `/` | 302 到唯一已注册功能的页面；注册了多个功能时返回一个简单的功能列表页 |
| GET | `/bt8` | BT8 页面（等价于现有的 `bt8_page.html`） |
| GET | `/bt8/` | 同上 |
| GET | `/api/bt8/sample` | 内置示例输入（本地调试用） |
| POST | `/api/bt8/calc` | 调用 `bt8.linkrun`，原样返回其 JSON |
| POST | `/api/bt8/input` | 用 `MFGNUM/MFBLIN/YARNGRP` 查模型 700（`linkDMDatasetResult`），返回颜色行 |
| POST | `/api/bt8/preinput` | 用 `loginID + MFGNUM/MFBLIN/YARNGRP` 查主单据 TMESMFGPLN10X#727（`linkDMDatasetResult`），原样返回配棉要求的全部颜色行（空行集返回空 `rows`） |
| POST | `/api/bt8/presave` | 接收 `loginID` + 三个业务参数 + `rows`（每行 `MFMLIN/MATRATHY/TDGS`），打包成 `PREJSON` 提交主单据 727 动作脚本（`linkDMGridRowSubmit`，scriptType=4） |
| POST | `/api/bt8/history` | 用 `loginID` + 三个业务参数查模型 701（`linkDMDatasetResult`），原样返回上次保存的方案行 |
| POST | `/api/bt8/evaluate` | 用当前输入与给定的 X、桶位落位重算一个方案的指标（锁定方案与 701 恢复共用，5.6） |
| POST | `/api/bt8/confirm` | 组装并转发确认报文到 TotalLINK |
| GET | `/favicon.ico` | 204 |
| 其他 | — | 404，JSON `{"isSuccess":0,"message":"页面不存在"}` |

从 TotalLINK 打开的地址（唯一契约，参数见第 4 节）：

```
http://127.0.0.1:8765/bt8?loginID=<loginID>&MFGNUM=SFAA250700009&MFBLIN=120&YARNGRP=&lan=zh
```

旧的 `/`（直接返回页面）与 `/api/calc` 不再保留；页面与接口都按功能名命名，新增功能时不需要动已有路由。

---

## 3. 配置：`settings.json`

放在仓库根目录，**入库，不 gitignore**（内含内网地址与模型编号，属于环境配置）。

```json
{
  "server": { "host": "127.0.0.1", "port": 8765, "workers": 16 },
  "totallink": {
    "base_url": "https://link.bros.cn",
    "timeout": 30
  },
  "features": {
    "bt8": {
      "api": "/api/DataModel/linkDMGridRowSubmit",
      "dmCode": "TMESMFGPLN10X727X",
      "dmNum": 801,
      "scriptType": 4,
      "input": {
        "api": "/api/DataModel/linkDMDatasetResult",
        "dmCode": "TMESMFGPLN10X727X",
        "dmNum": 700
      },
      "history": {
        "input": {
          "api": "/api/DataModel/linkDMDatasetResult",
          "dmCode": "TMESMFGPLN10X727X",
          "dmNum": 701
        }
      },
      "pre": {
        "input": {
          "api": "/api/DataModel/linkDMDatasetResult",
          "dmCode": "TMESMFGPLN10X",
          "dmNum": 727
        },
        "save": {
          "api": "/api/DataModel/linkDMGridRowSubmit",
          "dmCode": "TMESMFGPLN10X",
          "dmNum": 727,
          "scriptType": 4
        }
      }
    }
  }
}
```

约定：

- `totallink.base_url` 只放服务根地址，`features.<name>.api` 放具体接口路径，两者拼接才是完整 URL。
- `timeout` 单次转发的超时秒数，默认 30。TotalLINK 迁移版在配额预检时可能让服务端等待 10–30 秒，10 秒偏紧。
- `server` 节可选，命令行 `--host/--port` 优先于它。
- `server.workers` 是搜索进程池的 worker 数，默认 16，取值 1–32；1 表示退回单进程（见 5.2）。
- 配置文件缺失或某功能缺 `base_url` 时，服务照常启动、计算照常可用，但该功能的「确认」按钮禁用并说明原因。
- `features.<name>.pre` 节（配棉要求页签，ADR-0004）：`pre.input` 查主单据 727，`pre.save` 提交主单据 727 动作脚本；`presave` 的 `rowData` 恰好一个 `PREJSON` 键装 rows 的 JSON 文本（键必须始终存在，否则脚本行级占位符不会被替换），`Para` 按模型参数顺序 `[MFGNUM, MFBLIN, YARNGRP]`。缺 `pre` 节时 `/api/bt8/preinput` 与 `/api/bt8/presave` 均禁用并说明原因，与 confirm 的降级模式一致；页面配置同时注入 `preEnabled`/`preReasonCode`。
- `features.<name>.history` 节（5.4，ADR-0005）：`history.input` 查模型 701。缺 `history` 节时页面跳过恢复，计算与确认照常。

---

## 4. URL 入参契约

打开页面的 URL 只有这一种形式：

```
http://127.0.0.1:8765/bt8?loginID=<loginID>&MFGNUM=SFAA250700009&MFBLIN=120&YARNGRP=&lan=zh
```

| 参数 | 必填 | 内容 | 说明 |
|---|---|---|---|
| `loginID` | 是 | LinkToken | 回传时原样放进请求体顶层同名字段；页面不显示、不写日志 |
| `MFGNUM` | 是 | 生产任务单号 | 与 `MFBLIN`、`YARNGRP` 一起就是模型 801 的 Para 顺序 |
| `MFBLIN` | 是 | 任务单行号 | |
| `YARNGRP` | 是（键必须存在，值可为空） | 纱线组/配料组 | 代码用「键是否存在」判断三个参数齐不齐，空组也要写 `YARNGRP=` |
| `lan` | 否 | 界面语言：`zh` 中文，`vie` 越南语 | 优先级高于浏览器本地记住的选择，只作用于本次打开；不带或无法识别时沿用本地记住的语言，首次打开默认越南语 |

约定：

- 页面打开后立即用 `MFGNUM/MFBLIN/YARNGRP` 调 `POST /api/bt8/input`，由本地服务查模型 700（`linkDMDatasetResult`）取颜色与色比；取到后进入平台模式（只读 + 可回传）并渲染输入，**不自动计算**——搜索由用户点「开始计算」触发。取不到给「重新读取任务单」重试入口，不退回本地计算。
- `Para` 与 `rowData` **由页面自己生成，不出现在 URL 里**：`Para = [MFGNUM, MFBLIN, YARNGRP]`，`rowData = {"PLANJSON": ""}`（回传 801 时由服务端把空值键填成方案 JSON）。`loginID` 同样只是回传时原样带上。
- 缺 `loginID` 或 `MFGNUM`/`MFBLIN` 为空（或 `YARNGRP` 键缺失）时，页面按本地调试模式打开：可编辑、可增删颜色、不回传，配棉要求页签禁用并说明原因。
- `xmin / xmax / maxtime / seed` **永不出现在 URL 里**。页面上保留默认值 `1.03 / 3.5 / 10 / 0`，允许操作员修改。
- 旧链接里的 `data` / `para` / `rowData`（JSON 或 URL-safe Base64）仍能解析、不报错，但只在三个业务参数缺失时生效；带三个业务参数时一律忽略。这三个参数不再写进规格、样例或 TotalLINK 模型行的链接。

> BROSDEV 环境的 `page_server` 超时配置为 120 秒：`linkDMGridRowSubmit` 在迁移版上实测约 50 秒返回（含配额预检等待），30 秒会超时。

---

## 5. 页面行为

### 5.1 只读与可改

按第 4 节的契约 URL 打开、模型 700 取到输入后进入平台模式：

- 行号（`MFMLIN`）、简称（`MFMSHO`）、色比（`MATRATCALC`）**只读**，用 `readonly` 而不是 `disabled`，方便操作员复制核对。
- 隐藏「添加颜色」与每行的删除按钮，颜色行数固定为模型 700 返回的条数。
- `PRIORITY`（优先）与 `POSITION`（固定桶位）**可改**——这是操作员唯一能调的两个输入。
- 搜索设置（`xmin/xmax/maxtime/seed`）可改，默认折叠，改动后需重新点「开始计算」。
- 改过 `PRIORITY/POSITION` 或搜索参数后，不自动重算；「开始计算」按钮始终可用。

取数期间平台模式尚未生效（输入暂时可编辑）；取到后自动切到只读并渲染输入，页面静止不计算，等用户点「开始计算」。取数失败则保持可编辑并给出重试入口。

颜色输入区是「表头一次 + 紧凑行」：行号、简称、色比、优先只在表头出现一次，颜色行只放输入控件与 chip，不再每行重复标签（需求 4）。A–H chip 自明，「固定桶位」不写标签（只作 chip 组的读屏 `aria-label`）。不新增折叠控件；平台模式行数固定，本地调试模式多一列删除按钮。

取到输入后立即按 5.4 查 701 恢复上次确认方案；恢复与计算互不阻塞。

不带任务单参数打开（本地调试）：维持现有行为，所有字段可编辑、可增删颜色行。

### 5.2 计算

`POST /api/bt8/calc` 的输入输出契约不变，服务端仍在锁内调用 `bt8.linkrun` 并原样返回，同一时间只算一单。

- 池：`page_server.py` 启动时按 `server.workers`（默认 16）建一个常驻进程池，`linkrun` 把种子搜索按 worker 数切块并行跑，合并后仍走现有的去重、精修、多样性选优流程。`workers=1` 时退回单进程。
- 可复现：每块的随机数由 `(seed, 块索引)` 派生，合并顺序固定；同一版本、同一输入、同一 seed 必然给出同一结果。跨版本不保证逐位一致。
- 默认 `maxtime` 从 30 秒降到 10 秒（页面默认值、`SAMPLE_PAYLOAD`、§4 默认值同步）。
- 验收：在 `SFAA250700009/120/` 与内置样例上，10 秒版的最好方案累计相对误差不高于旧版 30 秒，方案数量不少于旧版 30 秒。基准数据与对比结果写进 issue，不写进本规格。

### 5.3 配棉要求页签（ADR-0004，issue #6）

「颜色与色比」区块顶部两个页签：配色计算（默认）/ 配棉要求（越南语 Yêu cầu phối bông）。

- 数据来自主单据模型 `TMESMFGPLN10X#727`（`/api/bt8/preinput`）；首次切到页签时取数，失败给「重新读取配棉要求」重试。
- 列：行号、简称（727 的 `CPNITMVER`，与 700 的 `MFMSHO` 同源）、配棉比 MATRAT（只读）、混预 MATRATHY（可编辑）、条搭根数 TDGS（可编辑）、条搭克重 TDKZ（只读，按配料组共享）；MATPOS 不展示不修改。MATRATHY/TDGS 为空（模型返回 NULL）表示 0。
- 表格与配色计算页同宽：固定列宽（`table-layout:fixed` + `colgroup`），混预只放数字输入框；条搭根数是一位整数、条搭克重是两位整数，两列按一位/两位数字收窄。简称与只读数字列放不下时省略号并把全文放进 `title`；中/越表头在窄列里换行。输入面板不出现横向滚动条。
- 合计行只含配棉比与混预。
- 保存：校验混预/条搭根数为非负数字（空按 0），非法值点名列出问题行；通过后全量行经 `/api/bt8/presave` 提交；失败保留编辑内容可再点保存重试。
- 保存成功：自动重取牵伸计算输入（700）刷新颜色与色比、清空旧方案与锁定、清除确认状态与状态条、切回配色页签，**不自动开始计算**。
- 非平台模式（缺 `loginID`，或 `MFGNUM/MFBLIN/YARNGRP` 三个参数不齐、700 输入还没取到）或配置缺 `pre` 节时页签禁用并提示原因（`preEnabled` / `preReasonCode`）；zh/vi 文案随页签整块重绘。

### 5.4 上次确认方案与锁定方案的恢复（701，ADR-0005、ADR-0006）

平台模式取到 700 输入后，页面立刻用同一组业务参数查模型 701，把上次确认的方案与已锁定方案放回界面。

- 请求 `POST /api/bt8/history`，体 `{loginID, MFGNUM, MFBLIN, YARNGRP}`；服务端转发 `linkDMDatasetResult`（`features.bt8.history.input`，dmNum 701），原样返回 `rows`。
- 701 每行一个方案：`RESNUM`（方案序号）、`RESFLG`（1 = 已确认；DataSet 序列化为布尔 `true/false`）、`LOCKFLG`（1 = 锁定；同样可能序列化为布尔）、`X1/X2/X3`、`CUMVAR`、`CREUSR`、`CRETIM`，以及 8 个桶位行号 `MFMLINA`–`MFMLINH`（2026-12-04 BROSDEV 实测列名；同时返回的 `COLDESA`–`COLDESH` 是简称，恢复不用）。服务端原样转发，页面按 A–H 取这 8 列。
- 选行：先取 `RESFLG=1` 的行（多行时取 `RESNUM` 最大的一个）作为确认方案，放 `rank=1`；再取其余 `LOCKFLG=1` 的行按 `RESNUM` 升序追加。用 5.6 的去重键（8 桶位颜色序列 + `X1/X2/X3`）去重，确认方案已覆盖同一方案时不重复恢复。
- 没有确认行但有锁定行时，锁定行按 `RESNUM` 升序从 `rank=1` 开始，不设置确认状态、不显示确认状态条；恢复出任何锁定行时，状态行提示「已恢复 N 个已锁定方案」。
- 每条恢复行独立处理：把 `MFMLINA`–`MFMLINH` 按桶位顺序映射到当前 700 的 `MFMLIN`；映射成功后把 `assign`（`bucket/color/colordes/colorsho/x`，`x` 按组取 `X1/1.00/X2/X3`）与 `X1/X2/X3` 交给 `POST /api/bt8/evaluate` 重算指标，得到与计算同形的方案对象。缺行号或行号在当前 700 里找不到的方案**不按名称兜底**：确认行失败提示「上次确认方案的颜色行已变化，无法恢复」；锁定行失败逐个跳过，有失败时状态行再提示「N 个已锁定方案的颜色行已变化，无法恢复」；都不阻断其余恢复与计算。
- 恢复出的确认方案：放在 `results` 第一位、`rank=1`，锁定并标为已确认：环锁定，状态条显示「上次已确认方案 NN · 计算人 · 时间」（时间取 `CRETIM`，`CREUSR` 为空时省略该段）；不显示「已于 HH:MM 提交」，本次会话没有提交动作。
- 恢复出的其余锁定方案：`_locked = true`，不标为已确认；重算时按 5.6 与锁定方案一起保留、合并。
- `CUMVAR` 存的是确认当时的 `cum_error`（比例，绝对差之和，如 `0.0271`），不是 `cum_error_pct`；页面把它乘 100 换成百分点后与重算的 `cum_error_pct` 比，相差超过 0.01 个百分点时，状态条追加「目标色比已变化，误差已按当前目标重算」。该对比只用于确认行；锁定行按当前目标重算，不提示目标色比变化。
- 701 查询失败、既没有确认行也没有锁定行、配置缺 `history` 节：只给一行提示或不提示，不阻断计算，不设重试按钮。
- 恢复发生在 700 输入渲染完成之后、用户点「开始计算」之前；之后点计算按 5.6 合并。
- 需求 3 的「保存用户自定义设置」按钮不做：平台模式的恢复由 701 承担，本地调试模式仍在计算成功后写 localStorage。

### 5.5 方案落位回填（需求 5、8）

用户主动点选一个方案（表格行点击、回车、方案切换）时，把该方案的 8 个桶位落位写回左侧颜色表的 `POSITION` 并高亮。

- 每个颜色行的 `POSITION` **重设**为该方案里它占据的桶位，不是追加。
- 被改写的颜色行整行加高亮，对应的桶位 chip 也高亮；高亮保持到下一次改输入或再选方案。
- 圆环上的手工对换（组内交换、整组交换）后，同样把新落位写回左侧并高亮。
- **算完自动选中的第一个方案不触发回填**：只有用户主动点选才回填，避免一次计算就把桶位全部钉死。
- 回填只改输入，不自动重算；用户点「开始计算」才按新的 POSITION 搜索。
- 「开始计算」上方显示「已固定 N 个桶位」，N 为被 `POSITION` 固定住的桶位个数（同一桶位只算一次），没有固定时不显示。
- 同一状态行内提供「清除位置」行内链接（issue #12）：一键清空每一行的 `POSITION` 与回填高亮；保留计算结果、当前选中方案、锁定与确认状态，不自动重算，不弹二次确认。清除后焦点移到「开始计算」。N = 0 时随状态行一起隐藏；平台模式与计算进行中同样可用。

### 5.6 方案锁定与增量结果（需求 8、9）

全部方案每行一个锁定开关（§6 的 `锁` 列）；锁定的方案在重新计算时保留。

- 重算时：锁定方案排在最前，按锁定时的相对次序；新结果按算法返回顺序接在后面。
- 去重：键为「8 桶位颜色序列（`assign[i].color`）+ `X1/X2/X3`」。与锁定方案重复的新结果丢弃，新结果之间重复的保留第一个。
- 合并后整体重新编号 1..n；`#`、状态条、确认按钮文案都按新编号。
- 已确认的方案强制锁定，开关不可取消；改确认对象只能走 7.1 的「改为确认此方案」。
- 锁定方案在重算时经 `/api/bt8/evaluate` 按**当前优先色标记**与当前目标色比重算 `priority_ok`、`warnings` 与误差，不用旧值；不校验新的 POSITION（POSITION 只约束搜索）。
- 配棉要求保存会改目标色比，按 5.3 清空全部方案、锁定与确认状态。
- 锁定状态在点「确认方案」时随全量 `PLANJSON` 快照写入 `MFGMATBTS.LOCKFLG`（每个 `result` 带 `locked` 布尔，801 落库）；勾选/取消只改当前会话内存，未确认就关页面则丢失，下次打开按 5.4 恢复。已确认方案强制锁定，回传时同样记为 `locked=true`。

`POST /api/bt8/evaluate` 请求体：

```json
{
  "data": [ {"MFMLIN": 20, "MFMSHO": "FWP 特白条", "MFMDES": "…", "MATRATCALC": 28, "PRIORITY": 0}, … ],
  "x": [1.97, 1.29, 2.11],
  "colors": [20, 112, 120, 150, 99999, 20, 112, 120]
}
```

- `x` 即 `X1/X2/X3`；`colors` 按 A–H 顺序给 8 个 `MFMLIN`。
- 返回 `{isSuccess: 1, plan: {…}}`，`plan` 与 `linkrun` 的单个结果同形（不含 `rank`）：`assign` 8 项、每色一行 `colors`、`X1/X2/X3`、`cum_error`、`cum_error_pct`、`cum_rel_error`、`cum_rel_error_pct`、`total_feed_speed_D`、`priority_ok`、`warnings`，`stage_label` 固定为 `evaluate`。
- 计算口径与 `linkrun` 一致：`w = [1/X1, 1, 1/X2, 1/X3]`，`D = 2·Σw`，桶位色比 = `w_g/D·100`；单色实际占比为该色全部桶位色比之和；误差与阈值见第 11 节。
- 行号在当前 `data` 里找不到：`isSuccess:0`、`code:"history_row_missing"`、`errorParams.lines` 列出缺失行号。

---

## 6. 全部方案表格

列定义（从左到右）：

| 列 | 内容 |
|---|---|
| `#` | 行号，两位补零；已确认的方案后跟一个 `✓` |
| `锁` | 锁定开关。勾选后该方案在重算时保留（5.6）；已确认的方案强制勾选且不可取消；从 701 恢复的锁定方案保持勾选 |
| `X1` `X2` `X3` | 两位小数 |
| `总牵伸 D` | 两位小数 |
| `累计相对误差` | `cum_rel_error_pct` + `%`；各颜色**相对误差**之和（`abs(实际 − 目标) / 目标`）。`cum_error` / `cum_error_pct` 保持旧语义（绝对百分点差之和，写入 `MFGMATBTS.CUMVAR`），页面不再展示 |
| `优先色误差` | **新增**。所有优先色的最大相对误差；没有优先色时显示 `—`。阈值 2%，超过用错误色 |
| `告警` | **新增**。`warnings.length`；0 显示 `—`；有条数时用错误色，悬停显示全部告警文本（换行分隔） |
| `排布` | **新增**。四组简写，`FWP 特白条+HY 条子 / … / 白棉条+白棉条`；每个名称超过 4 个字符截断为前 3 字加 `…`，`title` 显示全称 |

其他：

- 删除原有的「优先色：达标 / 未达标」列——达标与否由「优先色误差」直接读出，避免没设优先色时整列都是 `—`。
- 列宽固定、单元格 `white-space: nowrap`，超长不换行，避免表格被撑开；排布列允许内部省略号。
- 排序沿用算法返回顺序 `(优先色未达标, 累计相对误差)`，前端不二次排序；锁定的方案不受排序影响，固定在前（5.6）。
- 表格行点击/回车仍切换详情区，并按 5.5 回填左侧 POSITION。

显示精度（需求 1、2）：页面所有数值统一两位小数，包括色比、目标/实际/误差、`X1/X2/X3`、`总牵伸 D`、优先色误差；唯一例外是计时「已用 xx.x 秒」保留一位。回传 JSON 里的数值精度不变，只改显示。

方案详情头部：方案序号、徽标右侧固定显示三个牵伸 `X1 1.97 · X2 1.29 · X3 2.11`（需求 7）；`总牵伸 D` 仍只在环中心。

环形排布（需求 1）：色号（简称）加粗放大为主信息，色比次之，桶位字母 A–H 缩小并降低不透明度。色比仍按桶位显示，同一组的两个桶位显示同一个值。

已知限制：`优先色误差` 来自对 `colors[]` 字符串的解析，若颜色名称本身含 `: ` / ` -> ` / ` ( ` 会切错。实现时按现有 `parseColorLine` 的容错方式处理；遇到真实名称触发时再考虑让 `bt8.py` 额外返回结构化字段，不在本次范围。

---

## 7. 确认与回传

### 7.1 交互

- 全页**只允许一个最终确认**。
- 未确认时：方案详情下方是「确认方案 N」按钮。
- 已有确认方案时：
  - 该方案显示「已于 HH:MM 提交 TotalLINK（HTTP 200）」，圆环锁定、不能再调排布，`锁` 开关强制勾选且不可取消（5.6）；
  - 其他方案的按钮变成「改为确认此方案」，点击即替换原确认并重新回传全量（报文里只带一个 `confirmedRank`）；
  - 顶部出现状态条「方案 03 已确认，可以关闭页面」（`Q4-D`），切换方案时状态条仍显示已确认的那个。
- 从 701 恢复的已确认方案同样锁定，但状态条按 5.4 的措辞显示上次确认信息，不显示「已于 HH:MM 提交」。
- 回传失败：显示原因与「重试回传」，**不锁定**方案，可以继续比较其他方案。

### 7.2 页面 → 本地服务

`POST /api/bt8/confirm`：

```json
{
  "loginID": "<token>",
  "para": ["<MFGNUM>", "<MFBLIN>", "<YARNGRP>"],
  "rowData": { "PLANJSON": "" },
  "payload": {
    "isSuccess": 1,
    "confirmedRank": 3,
    "results": [
      { "rank": 1, "locked": true, "X1": 1.97, "X2": 1.29, "X3": 2.11,
        "cum_error": 0.00002, "cum_error_pct": 0.0002,
        "cum_rel_error": 0.0791, "cum_rel_error_pct": 7.91,
        "total_feed_speed_D": 5.513483, "btstot": 25, "stage_label": "scipy",
        "priority_ok": true, "warnings": [],
        "assign": [ …8 项… ], "colors": [ … ] },
      …
    ]
  }
}
```

- `para` 与 `rowData` 由页面按 URL 的三个业务参数生成（`[MFGNUM, MFBLIN, YARNGRP]` 与 `{"PLANJSON": ""}`），不从 URL 读取；`rowData` 的唯一空值键由服务端填入方案 JSON。
- `results` 是**全部方案**，按界面顺序；每个方案是 `bt8.linkrun` 原始字段，只额外补 `rank`（1 起）与 `locked`。
- `locked` 是该方案在界面是否锁定；本次确认的 `rank` 额外强制为 `true`（取 `r._locked || index + 1 === confirmedRank`，不要复用 `isPlanLocked()`——它会把「改为确认此方案」时的旧确认方案也算作锁定）。801 用它写 `MFGMATBTS.LOCKFLG`，与 `confirmedRank` 写 `RESFLG` 相互独立。
- 不再为确认的方案加 `confirmed` 布尔——`rank` + `confirmedRank` 已经足够，避免两处真相。
- 方案对象里保留 `assign` 与 `colors`，服务端需要完整排布与配色明细。
- `btstot` 是该方案使用的整组 `MATRATCALC` 在牵伸归一前的合计，通常为 `100`。若扣除条搭后合计为 25%，报文填 `25`。计算和重算都返回该字段。

### 7.3 本地服务 → TotalLINK

拼成 `linkDMGridRowSubmit` 的请求体，POST 到 `base_url + api`：

```json
{
  "loginID": "<token>",
  "par": {
    "dm": { "dmCode": "TMESMFGPLN10X727X", "dmNum": 801,
            "Para": ["<MFGNUM>", "<MFBLIN>", "<YARNGRP>"] },
    "scriptType": 4,
    "rowData": { "PLANJSON": "<7.2 的 payload 序列化成字符串>" }
  }
}
```

- 空值键由服务端替换为 JSON 字符串；`rowData` 的其余键原样提交。
- 请求头：`Content-Type: application/json`，另带 `X-Bt8-Event: plan.confirmed` 便于排查。
- 不跟随重定向。

### 7.4 结果判定

TotalLINK 的返回是 `linkResult`，**`isSuccess` 是字符串**：

1. `str(isSuccess).lower() == "true"` 才算成功；
2. `action` 为 `prevent` / `confirm` 一律按失败处理并显示 `message`（`confirm` 需要人工确认，自动化流程应终止）；
3. `data` 为字符串时是错误码：
   - `InvalidLinkToken` → 提示「登录已失效，请让 TotalLINK 重新打开此页面」，不自动重新登录；
   - `AccessFail` → 「当前用户没有该模型的提交权限」；
   - `ModelNotExist` → 「模型 dmCode/dmNum 配置不正确」；
   - `NoConnection` → 「TotalLINK 服务端连接异常」；
4. `data` 明确报告正数行数时，在成功提示中显示该行数。模型动作返回 `0` 时只显示提交成功。

### 7.5 安全

- 服务只监听 `127.0.0.1`。
- `/api/<feature>/confirm` 校验 `Origin`：带了 `Origin` 且主机不是 `127.0.0.1 / localhost / ::1` 的请求直接 403，防止别的网站借浏览器转发。
- `loginID` 不写入任何日志或页面元素；日志里最多记录"已带 token"。

### 7.6 模型 801 落库

[801 动作脚本](../../BROTEX/reference/TMESMFGPLN10X727X%23801-牵伸计算结果处理.xml)读取 `PLANJSON`，按 `MFGNUM`、`MFBLIN`、`YARNGRP` 覆盖原记录。全部方案写入 `MFGMATBTS`，以方案数组中的顺序（从 1 起）填写 `RESNUM`。`confirmedRank` 对应的方案标为 `RESFLG=1`，其余方案标为 `0`。确认方案同时写入 `MFGMATBTSRES`，每个筒位一行，共八行。

| 字段 | 取值 |
| --- | --- |
| `POS`、`MFMLIN`、`COLDES`、`COLSHO` | 所选方案 `assign` 中 A–H 各筒位的编号、材料行号、名称和简称 |
| `MATRAT` | 对应筒位的实际百分比，取 `assign.speed`。20% 存为 `20` |
| `BTSTOT` | 方案级 `btstot`，八行使用同一个值。旧报文缺该字段时，801 按模型 700 的计算口径，从当前数据汇总归一前的计算色比 |
| `LINKAPPRROW` | 按 A–H 顺序扫描，按 `MFMLIN` 首次出现分配 `A02`、`B02` 等。同一 `MFMLIN` 复用颜色 |
| `RESNUM`、`CREUSR`、`CRETIM` | 确认方案编号、操作用户和创建时间 |
| `COCEXT` | 空字符串 |

801 在同一个事务中保存方案快照和确认明细，并更新生产要求中的混预、混一备注。提交前校验确认明细共八行，且所有行的 `BTSTOT` 一致。写入失败时整笔回滚。

---

## 8. 代码结构

```
Pyscript/
├── settings.json            # 新增，入库
├── page_server.py           # 新增：环境级入口（路由、配置、转发、搜索进程池）
└── BROTEX/
    ├── bt8.py               # 仅并行化：linkrun 契约不变（5.2）
    ├── bt8_page.py          # 改为「功能模块」：不再自带 main
    ├── bt8_page.html        # 改造
    └── test_bt8_page.py     # 改为测 page_server + bt8 功能
```

### 8.1 功能注册

`page_server.py` 里维护一个注册表，新增功能只加一行：

```python
FEATURES = {
    'bt8': importlib.import_module('BROTEX.bt8_page'),
}
```

每个功能模块暴露：

| 名字 | 用途 |
|---|---|
| `PAGE_FILE` | 页面 HTML 路径 |
| `calc(raw_text) -> str` | 接收请求体原文，返回 `linkrun` 的结果 JSON 文本 |
| `build_submit(feature_conf, login_id, para, row_data, payload) -> dict` | 组装发往 TotalLINK 的请求体 |
| `evaluate(raw_text) -> str` | 按 5.6 的契约重算单个方案 |
| `SAMPLE_PAYLOAD` | 可选，`/api/<feature>/sample` 用 |

路由层的转发、超时、`Origin` 校验、错误映射都是公共逻辑，写在 `page_server.py`，不放进功能模块。

### 8.2 启动

```bash
python page_server.py                 # 默认 127.0.0.1:8765，启动后打开 /bt8
python page_server.py --port 9000
python page_server.py --no-open
```

`BROTEX/bt8_page.py` 不再作为入口；相关说明与测试同步更新。

---

## 9. 错误处理清单

| 场景 | 页面表现 |
|---|---|
| 缺 `settings.json` 或 `totallink.base_url` 为空 | 计算正常；确认按钮禁用，提示「未配置 TotalLINK 地址」 |
| 缺 `loginID` | 确认按钮禁用，提示「缺少登录凭据」 |
| `MFGNUM`/`MFBLIN` 为空或 `YARNGRP` 键缺失 | 按本地调试模式打开（可编辑、不回传）；配棉要求页签禁用并提示缺任务单参数 |
| 旧链接的 `para` 不是 JSON 数组 / `rowData` 空值键数量 ≠ 1 | 只有三个业务参数缺失时才会读到：表单区报错，不进入平台模式 |
| 旧链接的 `data` 解析失败 | 表单区报错并回退到本地保存的输入（只有旧链接会走到） |
| 计算服务不可达 | 现有提示不变 |
| 输入查询失败（网络/无权限/任务单无配色） | 表单区显示原因与「重新读取任务单」，不退回本地计算；连接层抖动由服务端自动重试一次 |
| 701 查询失败 / 无已确认行也无锁定行 / 缺 `history` 节 | 状态区一行提示或不提示，不影响计算与确认，不设重试按钮 |
| 701 确认行缺行号，或行号在当前 700 找不到 | 跳过确认行并提示「上次确认方案的颜色行已变化，无法恢复」，不按名称兜底；锁定行照常恢复 |
| 701 锁定行缺行号，或行号在当前 700 找不到 | 逐条跳过该锁定行；有失败时状态行提示「N 个已锁定方案的颜色行已变化，无法恢复」，不阻断确认行与其他锁定行 |
| `CUMVAR` 与重算误差相差 > 0.01 个百分点 | 只对确认行：状态条追加「目标色比已变化，误差已按当前目标重算」 |
| 锁定方案重算失败（行号缺失） | 该方案不进入新结果，其余方案照常 |
| 回传网络失败 / 超时 | 「无法连接 TotalLINK：…」+「重试回传」，不锁定 |
| `InvalidLinkToken` / `AccessFail` / `ModelNotExist` / `NoConnection` | 按 7.4 的文案显示 |
| `action=confirm/prevent` | 显示 `message`，按失败处理 |

算法自身的无解返回（`/api/bt8/calc` 的 `isSuccess=0`）带 `errorCode` / `errorParams`，页面按当前语言渲染；`message` 仍为中文，供日志与旧调用方：

| `errorCode` | 含义 |
|---|---|
| `input_invalid` | 输入校验失败（`detail` 为具体原因） |
| `color_below_structural_min` | 色比低于结构最小单桶比例（`colors`、`min_pct`、`xmin`、`xmax`、`threshold_pct`） |
| `search_timeout` | 搜索超过 `maxtime` |
| `no_seed` | 未找到种子解（`tol_pct`、`seconds`） |
| `no_plan_meets_threshold` | 所有候选方案都超过相对误差阈值（`threshold_pct`、`rejected`、`name`、`target_pct`、`actual_pct`、`rel_pct`） |
| `position_infeasible` | POSITION 桶位约束无法满足（`rejected`） |
| `no_valid_plan` | 其他无有效方案 |
| `history_row_missing` | `/api/bt8/evaluate` 的落位行号在当前输入里找不到（`lines`） |

切换语言时错误面板会按 `errorCode` 重绘，不需要重新计算。

---

## 10. 测试与验收

### 10.1 自动化

沿用 `unittest`，起本地服务（端口 0）与一个假的 TotalLINK 上游：

- 路由：`/` 302 到 `/bt8`；`/bt8` 200 且含页面标题；`/api/bt8/calc` 返回契约；未知路径 404。
- URL 契约：`loginID + MFGNUM/MFBLIN/YARNGRP` 就能生成 `Para` 与 `{"PLANJSON": ""}`，旧参数被忽略且不报错；`YARNGRP` 空值键必须存在（Node 可用时抽出 `readUrlContext` 做逻辑验证，否则做源码断言）。
- 只读：最小 URL（三个业务参数，假上游返回 700 数据）时页面进入平台模式；不带参数时可编辑。
- 确认：页面生成的 `rowData` 空值键被填入 JSON；`Para` 进入 `par.dm.Para`；`scriptType` 与 `dmNum` 来自配置。
- 判定：假上游返回 `{"isSuccess":"true"}` 判成功；`"false"` + `InvalidLinkToken` 判失败；`action=prevent` 判失败。
- 安全：外站 `Origin` 403；缺 `loginID` 400/拒绝。
- 配置：`settings.json` 缺失时计算仍可用、确认被禁用。
- `evaluate`：给定 X 与落位，返回的 `D`、桶位色比、单色实际占比、误差与 `linkrun` 对同一排布的结果一致（数值误差 < 1e-6）；缺失行号返回 `history_row_missing`。
- 合并：锁定方案 + 新结果按「颜色序列 + X」去重，编号连续；已确认方案排第一且 `锁` 不可取消。
- 锁定回传：确认报文每个 `result` 带 `locked`，本次确认的 rank 为 `true`；「改为确认此方案」时旧确认方案不再被强制写成 `true`；801 对 `$.locked` 的 `true`/`1` 写 `LOCKFLG=1`，其余写 0。
- 701 映射：`RESFLG=1` 选行、缺行号跳过、`CUMVAR` 与重算差异触发提示（用假上游返回构造）。
- 701 锁定恢复：确认行固定 rank 1，其余 `LOCKFLG=1` 按 `RESNUM` 升序追加；无确认行时锁定行从 rank 1 开始且不显示确认状态条；`NULL/0/false` 视为未锁定；单条失败逐条跳过并汇总提示。
- 显示：`X1/X2/X3`、`D`、色比、误差都是两位小数；环形三行文本的字号/字重按 §6 的顺序；颜色表头只出现一次。
- 性能：`workers` 来自配置并生效；`workers=1` 单进程可跑通；全量单测不依赖外部网络。

### 10.2 手工验收

1. 按 `http://127.0.0.1:8765/bt8?loginID=<loginID>&MFGNUM=SFAA250700009&MFBLIN=120&YARNGRP=&lan=zh` 打开：先显示「读取任务单」，取到 700 输入后渲染输入、行号/简称/色比灰化只读，优先与桶位可点，配棉要求页签可点；页面不自动计算，点「开始计算」才出方案。
2. 改一个 `POSITION` 后点计算，结果随之变化。
3. 选一个方案点「确认方案 N」：TotalLINK 侧收到 `PLANJSON`，内容是全部方案 JSON，`confirmedRank` 指向所选方案，`results[i].rank` 与界面行号一致。
4. 再点另一个方案的「改为确认此方案」：重新回传，`confirmedRank` 变为新方案，旧方案不再带确认语义。
5. 断开网络点确认：报错并可重试，方案未锁定。
6. 手机宽度（375px）下表头不换行、排布列省略号正常。
7. 已确认过方案的任务单重新打开：直接出现该方案，环锁定，状态条含方案号、计算人、时间；点「开始计算」后它仍在第一位且带 `✓`。
8. 点选第二个方案：左侧所有颜色 `POSITION` 按该方案填好、行与 chip 高亮，「开始计算」上方显示「已固定 8 个桶位」；直接计算得到的方案排布与点选的一致。
9. 圆环上整组对换：左侧 `POSITION` 同步变化。
10. 锁定一个方案后改 seed 重算：锁定方案在第一位，新结果接在后面且无重复，编号连续；取消锁定再算，手工排条的方案消失。
11. 「已用 x.x 秒」是一位小数，其余数值两位小数；环形上色号最醒目、桶位字母最弱。
12. 配棉要求保存成功后：方案、锁定、状态条全部清空，颜色与色比刷新。
13. 点选方案后点状态行内「清除位置」：所有桶位 chip 取消、行高亮与「已固定 N 个桶位」状态行消失，结果、选中方案与锁定不变；焦点落在「开始计算」。
14. 锁定两个方案后点「确认方案」；重新打开同一任务单：上次确认方案在 rank 1，两个锁定方案都保持勾选并恢复。未点确认就关页面时，新增的锁定不恢复（仍只有上次确认与上次落库的锁定方案）。

---

## 11. 术语

| 词 | 含义 |
|---|---|
| 方案 | 算法返回的一条解，含 `X1/X2/X3`、`total_feed_speed_D`、8 桶位 `assign`、各色误差 `colors` |
| 排布 | 8 个桶位（A–H）上各放哪种颜色；由 `assign` 派生 |
| 组 | 两个速度相同的相邻桶位：AB、CD、EF、GH；CD 恒为 1.00 |
| 桶位 | A–H 共 8 个，输入里用 `POSITION` 固定某些颜色 |
| 色比合计 | `BTSTOT`，整组 `MATRATCALC` 归一前的合计，确认方案的 A–H 八行共用同一个值 |
| 相对误差 | 单色误差口径：`abs(实际比例 − 目标比例) / 目标比例`。小色比（如 0.71%）即使实际为 0 也会得到 100%，不会被绝对百分点差掩盖 |
| 累计误差 | 两个口径：`cum_error` = 绝对百分点差之和（保持旧语义，供 `CUMVAR`）；`cum_rel_error` = 相对误差之和（排序与页面展示） |
| 优先色 | `PRIORITY=1` 的颜色，相对误差阈值 2%（普通色 5%） |
| 告警 | 优先色相对误差超过阈值的提示，来自 `warnings[]`；普通色超阈值的方案会被算法直接剔除 |
| 结构下界 | 单色至少占 1 个桶位：当前 8 桶位结构下最小占比约 4.43%（`xmax=3.5`、其余组取 `xmin`）。目标色比低于它的颜色无解 |
| 确认 | 操作员选定唯一最终方案并提交 TotalLINK 的动作 |
| 回传 | 本地服务把全部方案 JSON 转发到 TotalLINK 模型行的过程 |
| 锁定 | 方案被勾选保留，重算时排在最前并与新结果合并；确认时随方案快照写入 `MFGMATBTS.LOCKFLG`，下次打开页面恢复。已确认方案强制锁定 |
| 恢复 | 打开页面时从 701 读回上次确认方案与全部锁定方案，按行号映射到当前 700 并重算 |
| 落位回填 | 点选方案后把它的 8 个桶位写进左侧 `POSITION`，并高亮被改动的行 |

---

## 12. 风险与未决

1. **报文体积**：`results` 含全部方案的 `assign` 与 `colors`，方案多时 JSON 可达数百 KB。本地服务拒绝超过 4 MiB 的请求体，801 使用 `NVARCHAR(MAX)` 解析 `PLANJSON`。
2. **颜色名称含分隔符**会让 `colors[]` 解析错位，影响「优先色误差」。真实数据触发再议。
3. **Token 来源**：由 TotalLINK 打开页面时下发，页面与本地服务都不负责登录与续期。
4. **701 列名**：已定为 `MFMLINA`–`MFMLINH`（2026-12-04 BROSDEV 实测，issue #9）；TotalLINK 侧再改列名时页面的 `mapHistoryLines` 要同步。
5. **进程池**：`workers` 越大内存占用越高（每进程一份 numpy/scipy 与输入数据）；8 桶位、5 色量级的输入下 16 worker 是默认值，内存吃紧时在 `settings.json` 调小，`workers=1` 退回单进程。
6. **锁定方案不校验 POSITION**：锁定方案可能与新的桶位约束冲突而仍被保留（5.6），操作员需自行核对排条是否可用。
7. **LOCKFLG 依赖 TotalLINK 侧模型**：801 要按 `$.locked` 写入、701 要返回该列；任一侧未同步时锁定不跨会话，页面仍按当前会话的锁定工作。加列之前的旧行没有 `LOCKFLG`，按未锁定处理。

---

## 13. 暂缓

以下两条本轮只记录，不实现、不开 issue。

- **需求 10：实际色比回写目标色比**。确认打样后，用实际值更新目标值（配棉比 / 700 的 `MATRATCALC`）。暂缓原因：实际值从哪来、由谁在什么时点触发，都还没有定义。
- **需求 11：精梳 J**。在色号后加 `J` 把普梳改为精梳（如 `SW` → `SWJ`），同一色号拆成 `SW` 与 `SWJ` 两个产品名，并分别显示各自占总量 100% 中的比例。暂缓原因：涉及 700/727 的产品主数据与命名规则，不是页面单侧能定的。
