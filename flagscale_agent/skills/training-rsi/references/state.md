# 版本记录与关联查询

`s` 指向 Skill 的 `scripts`。`state/records.py` 只依赖 Python 标准库。`state/links.py` 只读导出的 JSON，二者均可单文件运行。下列例子在一个新的本地临时目录内演示，示例数据只说明工具接口。

## 新建和追加

```bash
work=$(mktemp -d) || exit 1
db="$work/state.sqlite"
task="example-$(basename "$work")"
records() { python3 "$s/state/records.py" --db "$db" --task "$task" "$@"; }
records create
records append --write-id w1 --author main <<'JSON'
{"kind":"plan","id":"A","data":{"configuration":"a.json"}}
JSON
records append --write-id w2 --author experiment <<'JSON'
{"kind":"run","id":"R0","links":{"start":["plan/A@1"]},"data":{"trace":"capture.json","rank":0}}
JSON
records append --write-id w3 --author attribution <<'JSON'
{"kind":"point","id":"X","links":{"source":["run/R0@1"]},"data":{"observation":"发送晚到","event":"capture:37"}}
JSON
records append --write-id w4 --author design <<'JSON'
[
  {"kind":"plan","id":"B","links":{"parent":["plan/A@1"],"points":["point/X@1"]},"data":{"configuration":"b.json","priority":"先测","reason":"可隔离发送开销"}},
  {"kind":"plan","id":"C","links":{"parent":["plan/A@1"],"points":["point/X@1"]},"data":{"configuration":"c.json","priority":"待补证"}},
  {"kind":"prediction","id":"B","links":{"plan":["plan/B@1"]},"data":{"step_ms":12.3,"peak_bytes":{"0":8000}}}
]
JSON
records append --write-id w5 --author experiment <<'JSON'
{"kind":"run","id":"R1","links":{"plan":["plan/B@1"],"estimate":["prediction/B@1"]},"data":{"step_ms":14,"peak_bytes":{"0":8500},"log":"r1.log"}}
JSON
records append --write-id w6 --author design <<'JSON'
{"kind":"prediction","id":"B","expected":1,"links":{"plan":["plan/B@1"],"basis":["run/R1@1"]},"data":{"step_ms":13.8,"peak_bytes":{"0":8600}}}
JSON
```

- `create` 独占创建文件，父目录须存在。`--task` 绑定本轮唯一标识。恢复时沿用原路径和标识。数据库留在支持 SQLite 文件锁的本地磁盘。并发写入通过事务串行化，文件权限和 Worker 授权由调用方管理，`--author` 仅用于记录来源。
- `kind`、`id` 为任意非空名称，保留 `/` 和 `@` 用作引用分隔符。`data` 是自定义 JSON 对象。`links` 的关系名由调用者定义，值是精确引用数组。可引用已保存或本批内的 `kind/id@version`。引用未找到、版本冲突或同批重复键时整批回滚。
- `expected` 是写入时该键应有的旧版本号。新键从 0 开始，可省略。更新时传旧版本号及完整的 `data`、`links`，版本自动加一。未重传的字段不会继承，历史版本仍在。每批生成一个全库 `revision`。若整批依赖某次快照，可加 `--if-revision N`。
- 同一任务的每次新写入使用唯一 `--write-id`。写入响应丢失时用原编号、原作者和原内容重试，可取回原回执。写入冲突时重新读取、核对差异后用新编号提交。该机制只为数据库写入去重，不处理外部作业。

## 快照、导出和追溯

```bash
records snapshot
records snapshot --kind plan
records snapshot --at 4 --kind prediction --id B
records history --kind prediction --id B
records history > "$work/history.json"
python3 "$s/state/links.py" run/R1@1 outgoing < "$work/history.json"
python3 "$s/state/links.py" point/X@1 incoming --kind run < "$work/history.json"
python3 "$s/state/links.py" plan/B@1 shared --relation points --kind plan < "$work/history.json"
```

`snapshot` 取同一修订时刻各键的最新版本。`history` 包含截至该修订的所有版本。两者支持 `--at`、`--kind`、`--id`，默认按写入顺序输出。示例中第 4 次提交时 B 的预测是 12.3 ms。第 6 次提交后最新预测为 13.8 ms，R1 仍引用第一次预测。

给 `links.py` 传入未过滤的完整历史。`outgoing` 查引用的上游证据，`incoming` 查下游引用者，默认沿显式边递归，`--direct` 仅取相邻记录。`shared` 查直接引用了同一版本的其他记录，返回共同引用。`--relation` 可重复指定以过滤边，`--kind` 过滤输出。不同版本之间仅按实际写入的链接连通。多个版本共用证据时可分别查询，避免把旧的结果误归于新版。
