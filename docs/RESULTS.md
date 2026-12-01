# V5 评测成绩 / V5 Results

下表记录历史 V5 评测的 Pass@1。均分对五个评测套件等权平均。

| 模型 | Pi Heldout | OpenCode Heldout | mini-swe-agent Heldout | SWE-Pi | SWE-OpenCode | 五套均分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen3.5-9B | 36.92% | 38.85% | 32.31% | 23.33% | 34.17% | 33.12% |
| Pi seed2 | 56.15% | 51.15% | 44.62% | 41.67% | 32.50% | 45.22% |
| Pi Soup（QR-SVD） | 47.69% | 48.85% | 42.31% | 42.50% | 40.00% | 44.27% |
| Super Adapter（等权拼接） | 45.00% | 47.31% | 37.69% | 43.33% | 38.33% | 42.33% |

- Pi、OpenCode 和 mini-swe-agent 共用 65 道留出题。Pi 和 OpenCode 使用种子 `101–104`，mini-swe-agent 使用 `101–102`。
- SWE-Pi 和 SWE-OpenCode 共用固定的 60 道 SWE-bench Verified 子集，使用种子 `101–102`。历史结果来自本地轻量评分，官方 Docker 复判仅覆盖抽查样本。
- 表中是历史点估计。不同工具的表现会变化，选择推荐 Adapter 时参考了这批评测。统计检验、抽查结果和复现命令见[复现指南](REPRODUCIBILITY.md)。

[完整逐套评测报告 / Full per-suite evaluation reports](https://huggingface.co/XDE10/Qwen3.5-9B-Harness-Adapters-v5/tree/e986f449fc8e6545efa87b1ddfb0e4a30851d49e/results)
