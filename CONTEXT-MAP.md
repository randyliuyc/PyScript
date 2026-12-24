# Context Map

## Contexts

- [BROTEX](./BROTEX/CONTEXT.md) - 牵伸计算、混纺配色等纺织工艺算法程序
- [Tamper](./Tamper/CONTEXT.md) - TotalLINK 业务系统与用友 T+ 财务/进销存系统的接口对接（LinkPython 程序）

## Relationships

- **Tamper -> BROTEX**: Tamper 的 TotalLINK 模型可通过 `CALLFUNCTION~LINKPYTHON~` 调用 BROTEX 下的算法程序（如 bt8.py）完成本地计算
