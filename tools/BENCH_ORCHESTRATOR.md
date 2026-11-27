# Terminal benchmark — DeepDolphin orchestration

200 subtasks, mock engine with 5 ms latency each.

| concurrency | wall (s) | subtasks/s | ideal (s) | efficiency | p50 latency (ms) | executions recorded |
|---|---|---|---|---|---|---|
| 1 | 1.045 | 191.3 | 1.0 | 96% | 5.1 | 200 |
| 2 | 0.527 | 379.2 | 0.5 | 95% | 5.1 | 200 |
| 4 | 0.272 | 734.0 | 0.25 | 92% | 5.1 | 200 |
| 8 | 0.139 | 1442.2 | 0.125 | 90% | 5.1 | 200 |

Efficiency = ideal wall / actual wall (1.0 = perfect scaling). Every subtask produces an execution + resource_usage + result row, so the DB write path is included in the timing.
