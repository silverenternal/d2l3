# Rust + tch-rs 实现 MLP 实验

这是一个用 Rust 写的 MLP 分类实验，参考了 d2l 里面 `mlp-scratch`
和 `mlp-concise` 两种写法。

本项目使用 MNIST 数据集。Fashion-MNIST 和 MNIST 文件格式类似，但
`tch-rs` 自带的是 MNIST 读取函数，所以这里先使用 MNIST。

## 文件说明

- `src/mlp_scratch.rs`：从零开始写 MLP，不直接使用 `nn::linear`
- `src/mlp_concise.rs`：使用 `tch::nn::seq` 和 `nn::linear`
- `src/train.rs`：训练和测试函数
- `src/data.rs`：下载并读取 MNIST
- `src/activations.rs`：激活函数相关代码
- `src/plot_data.rs`：生成 PReLU 曲线数据

## 运行方法

当前依赖使用 `tch = 0.23`，对应 libtorch 2.10。

```bash
cargo run
```

第一次运行时会自动下载 MNIST 到 `data/` 目录。训练结束后会生成：

- `results.md`
- `prelu_function.csv`
- `prelu_derivative.csv`

默认参数在 `src/train.rs` 的 `TrainConfig` 中设置：

- `epochs = 2`
- `batch_size = 256`
- `learning_rate = 0.001`
