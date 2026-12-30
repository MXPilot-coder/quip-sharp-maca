# QuIP# · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [评测](EVALUATION.zh-CN.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**E8P12 权重解码、Hadamard 变换及两层推理**

开发阶段实卡重复测试 · 2026-12-22  
在补丁版的 2 组必测进程记录中，CPU 参考和设备输出共比较 17,408 个元素，零超差。含重复比较。此处记录的是功能结果，正式 E2/E3 和性能评估仍待完成。

> 仅覆盖所用码本和单样本、批量输入。

## 先核对已有结果

电脑上只需 Git 和 Python 3.10+，克隆后无需联网、模型或显卡。


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-quip-sharp-0d062cd2.git
cd maca-quip-sharp-0d062cd2
python3 -IB evaluate.py --verify
```


看到 `VERIFIED` 表示文件摘要、测试清单和历史结果一致。查看[结果摘要](results.json)与[逐项记录](EVALUATION.zh-CN.md)。

## 取得上游代码和补丁

[GPL-3.0](LICENSE) · [1d8f873e9a2a8b86b12bb1064c312c5689b77d98](https://github.com/Cornell-RelaxML/quip-sharp/tree/1d8f873e9a2a8b86b12bb1064c312c5689b77d98) · [补丁](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/Cornell-RelaxML/quip-sharp/tar.gz/1d8f873e9a2a8b86b12bb1064c312c5689b77d98 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


导出命令只写入全新的目录。测试器从相同压缩包单独解压和打补丁，不会读取或覆盖你的工作副本。

## 在 C550 上复跑

测试环境为单张 MetaX C550 切片、MACA 3.10.2.6、PyTorch 2.10.0+metax3.10.2.6 和 Python 3.12。 在已安装沐曦版 PyTorch 的 Linux 环境中执行。用普通用户创建独立环境，保留厂商提供的基础包。


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


每组成功会输出 `REPLAY_OK`。依赖文件仅含实测时额外安装的包，基础环境见 [environment.json](environment.json)。

## 补丁涉及的原文件

- [lib/codebook/__init__.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/__init__.py)
- [lib/codebook/latticee8_padded12.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py)
- [lib/utils/__init__.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/__init__.py)
- [lib/utils/data_utils.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/data_utils.py)
- [lib/utils/matmul_had.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/matmul_had.py)
