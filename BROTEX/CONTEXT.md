# BROTEX

牵伸计算、混纺配色等纺织工艺算法程序，及配套的 TotalLINK 页面（bt8_page）与模型对接。

## Language

### 配色计算

**配棉比（MATRAT）**：
MFGMAT 上记录的每种颜色（条子）的原始混合比例（%）。只读，来源于配棉单。
_Avoid_: 目标色比、配方比例

**混预（MATRATHY）**：
每颜色划给混预条（HY 条子）的色比份额；既从该颜色的配棉比中扣除，又汇总成配色输入里的 HY 条子行（行号 99999）。0 表示未填。
_Avoid_: HY 比、预混比、混预比

**条搭根数（TDGS）**：
每颜色参与并条条搭的根数，与条搭克重一起决定该颜色被条搭占用的比例。
_Avoid_: 根数

**条搭克重（TDKZ）**：
条搭的每米克重，物理上按配料组（OPECOD）存于 MFGOPD.GRPBAS，同一组多个颜色行共享一个值。只读展示，不由页面编辑。
_Avoid_: 克重、GRPBAS（页面/文档层用 TDKZ）

**计算色比（MATRATCALC）**：
配色计算的实际输入，由模型 700 按 `MATRAT − MATRATHY − 条搭占比` 折算；条搭占比 = `TDGS × TDKZ ÷ TOLKZ × 100`（TOLKZ = Σ(GRPQTY × GRPBAS)，全 0 时兜底 160）。仅折算结果 > 0 的行进入配色计算。
_Avoid_: 色比（与 MATRAT 混淆时）

### 页面与模型

**配棉要求**：
bt8 页面「颜色与色比」区的前置录入页签（越南语 Yêu cầu phối bông），数据来自主单据模型 TMESMFGPLN10X#727，可编辑混预与条搭根数并批量保存；保存后配色输入（模型 700）随之改变。MATPOS、条搭克重在此视图只读且不参与保存。
_Avoid_: 工艺数据、配面要求（笔误）、pre 页（内部代号）

**牵伸计算输入（模型 700）**：
attach 模型 TMESMFGPLN10X727X#700，按 MFGNUM/MFBLIN/YARNGRP 返回计算色比行，是配色计算的唯一数据源。
_Avoid_: 输入接口

**方案回传（模型 801）**：
attach 模型 TMESMFGPLN10X727X#801，bt8 页面确认方案后经 linkDMGridRowSubmit（scriptType=4）把全部方案 JSON 写入 rowData.PLANJSON，由服务端解析落库 MFGMATBTS。
_Avoid_: 提交接口

**锁定（LOCKFLG）**：
操作员勾选保留的方案；重算时优先保留，确认时随方案快照落到 TotalLINK，下次打开页面从 701 恢复。已确认方案强制锁定。
_Avoid_: 钉住、收藏、固定方案
