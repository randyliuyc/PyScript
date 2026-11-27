# ADR-0004: 配棉要求批量保存挂在主单据 727 的动作脚本，不新增 attach 模型

bt8 页面的配棉要求前置录入需要把全部颜色行的混预（MATRATHY）与条搭根数（TDGS）一次性批量保存。决策：不新增 attach 模型（曾拟 `TMESMFGPLN10X727X#710`，已否决），而是直接在主单据 `TMESMFGPLN10X#727` 上增加 scriptType=4 动作脚本（`SQLClear` 元素），页面经 `linkDMGridRowSubmit` 提交 `rowData.PREJSON`（行数组，每行 MFMLIN/MATRATHY/TDGS），服务端用 OPENJSON 展开后按 MFMLIN 批量 UPDATE MFGMAT。

选择挂主单据而不是新增模型，是因为保存语义与 727 的既有逐行编辑脚本（`SQLUpdateScript`，运行器 EditCols 同为 MATRATHY/TDGS/MATPOS）完全同域，参数契约（{0}/{1}/{2} = MFGNUM/MFBLIN/YARNGRP）直接复用，且少维护一个模型编号。

后果与约束：
- 727 是运行器日常单据，`SQLClear` 在运行器「清除/刷新」路径也可能被执行——动作脚本必须带**空载荷守卫**：`PREJSON` 为空/缺失时整体 no-op，只解析出有效行才执行 UPDATE。
- 页面保存契约与 727 绑定；将来若要把保存通道独立出去，需同步改 page_server 与页面配置。
- 逐行保存（`SQLUpdateScript`）与批量保存（`SQLClear`）并存于同一模型，互不影响：前者面向运行器单行回车，后者面向 bt8 页面整批提交。

实施补记（2026-11-27，issue #4）：
- 列型核实（`tlk model dict`，SYSTEMCODE/30 + conn=LINK01 + db=BROSDEV）：`MFGMAT.MATRATHY = decimal(9,6)`、`TDGS = smallint(2)`，脚本展开列型据此取 `DECIMAL(9,6)` / `SMALLINT`。
- 空载荷守卫为双判据：`ISNULL(@JSON,'')=''` 或 `@JSON LIKE CHAR(35)+'%'+CHAR(35)`（后者覆盖 rowData 缺 `PREJSON` 键时 `#PREJSON#` 字面残留的情形——实测服务端不替换缺失的行级占位符）。两种空载荷路径均静默 no-op。
- `Tamper/reference/TMESMFGPLN10X#727-新工艺要求.xml` 为导入快照，`MD5HASH` 仅为导出残留；导入时由服务端重算，再导入前无需手工清空。
