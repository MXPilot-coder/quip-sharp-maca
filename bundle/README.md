# QuIP# · MetaX C550

[简体中文](README.zh-CN.md) · [English](README.md) · [Evaluation](EVALUATION.md) · [MXPilot](https://www.gitlink.org.cn/MXPilot/mxpilot)

**E8P12 weight decoding, Hadamard transforms and two-layer inference**

Repeated local development checks · 2026-12-22  
The 2 required candidate runs recorded 17,408 element comparisons against CPU references with zero tolerance violations.Counts include repeated comparisons. Formal E2/E3 qualification and performance evaluation remain open.

> Only the selected codebook and single and batched examples are covered.

## Verify the saved results first

Install Git and Python 3.10+. After cloning, this step needs no network, model or GPU.


```bash
git clone https://www.gitlink.org.cn/MXPilot/maca-quip-sharp-0d062cd2.git
cd maca-quip-sharp-0d062cd2
python3 -IB evaluate.py --verify
```


`VERIFIED` means the manifests and recorded checks agree. Inspect the [results](results.json) and [case table](EVALUATION.md).

## Prepare the patched source

[GPL-3.0](LICENSE) · [1d8f873e9a2a8b86b12bb1064c312c5689b77d98](https://github.com/Cornell-RelaxML/quip-sharp/tree/1d8f873e9a2a8b86b12bb1064c312c5689b77d98) · [Patch](candidate.diff)


```bash
curl --fail --location --proto "=https" --proto-redir "=https" https://codeload.github.com/Cornell-RelaxML/quip-sharp/tar.gz/1d8f873e9a2a8b86b12bb1064c312c5689b77d98 -o upstream.tar.gz
python3 -IB evaluate.py --check-patch --archive upstream.tar.gz
python3 -IB evaluate.py --export patched-src --archive upstream.tar.gz
```


Export writes to a new directory. The test runner uses separate temporary trees. It leaves your working checkout untouched.

## Replay on C550

The recorded setup used one MetaX C550 slice, MACA 3.10.2.6, PyTorch 2.10.0+metax3.10.2.6 and Python 3.12. Use a Linux account without root privileges on a MetaX PyTorch installation. Keep vendor packages available in a fresh virtual environment.


```bash
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: --no-deps --require-hashes -r requirements.txt
python3 -IB evaluate.py --run --archive upstream.tar.gz
```


Each successful case prints `REPLAY_OK`. The requirements list contains only extra wheels. Check [environment.json](environment.json) for the base environment.

## Upstream files changed by this patch

- [lib/codebook/__init__.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/__init__.py)
- [lib/codebook/latticee8_padded12.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py)
- [lib/utils/__init__.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/__init__.py)
- [lib/utils/data_utils.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/data_utils.py)
- [lib/utils/matmul_had.py](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/utils/matmul_had.py)
